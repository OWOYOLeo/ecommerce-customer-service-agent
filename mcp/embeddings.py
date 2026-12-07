"""
知识库向量模型（ONNX 推理，不依赖 torch）。

tokenizers 分词 + onnxruntime 推理，与 ChromaDB 默认向量函数用的是同一套运行时，
所以换中文模型不需要往镜像里装 torch。

  - chroma-default：ChromaDB 默认的 all-MiniLM-L6-v2（英文模型），作为基线和回滚选项
  - bge-small-zh-v1.5 / bge-base-zh-v1.5：BAAI 中文模型，使用 Xenova 导出的 ONNX

模型文件放在 COMMERCEAGENT_MODEL_DIR（默认 data/models）下，按模型名分目录：
  <model_dir>/<name>/tokenizer.json、<model_dir>/<name>/onnx/model.onnx
下载：python -m mcp.embeddings download bge-small-zh-v1.5
"""
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np

# tokenizers 默认开多线程，进程 fork 后会刷警告；评测和服务都是单进程推理，关掉即可。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CHROMA_DEFAULT = "chroma-default"
DEFAULT_MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "models"
BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    pooling: str            # cls 或 mean
    dim: int
    query_instruction: str = ""
    # 查询是否默认加检索指令：按 evaluation/retrieval_eval.py 在自建 dev 集上的对比结果设定
    use_instruction: bool = True
    files: Sequence[str] = ("onnx/model.onnx", "tokenizer.json", "config.json")


MODEL_SPECS = {
    # dev 集上 small 不加指令更好（Recall@1 0.777 vs 0.700），base 加指令略好（0.746 vs 0.731）
    "bge-small-zh-v1.5": ModelSpec("Xenova/bge-small-zh-v1.5", "cls", 512, BGE_ZH_QUERY_INSTRUCTION, use_instruction=False),
    "bge-base-zh-v1.5": ModelSpec("Xenova/bge-base-zh-v1.5", "cls", 768, BGE_ZH_QUERY_INSTRUCTION, use_instruction=True),
}


def model_dir() -> pathlib.Path:
    return pathlib.Path(os.getenv("COMMERCEAGENT_MODEL_DIR") or DEFAULT_MODEL_DIR)


def pool(hidden: np.ndarray, attention_mask: np.ndarray, method: str) -> np.ndarray:
    """(batch, tokens, dim) 的隐藏状态池化成 (batch, dim)，并做 L2 归一化。"""
    if method == "cls":
        pooled = hidden[:, 0]
    elif method == "mean":
        mask = attention_mask[..., None].astype(hidden.dtype)
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
    else:
        raise ValueError(f"未知池化方式: {method}")
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.clip(norms, 1e-12, None)


class OnnxEmbedder:
    """ONNX 句向量模型；embed_documents 用于入库，embed_query 用于检索（可加检索指令）。"""

    def __init__(
        self,
        name: str,
        path: pathlib.Path,
        pooling: str,
        query_instruction: str = "",
        max_length: int = 512,
        batch_size: int = 32,
        session: Any = None,
        tokenizer: Any = None,
        tokenizer_file: Optional[pathlib.Path] = None,
        model_file: Optional[pathlib.Path] = None,
    ):
        self.name = name
        self.pooling = pooling
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        if tokenizer is None:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(tokenizer_file or path / "tokenizer.json"))
            pad_id = tokenizer.token_to_id("[PAD]")
            tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="[PAD]")
            tokenizer.enable_truncation(max_length=max_length)
        if session is None:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(model_file or path / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
            )
        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {item.name for item in session.get_inputs()}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors: List[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self._tokenizer.encode_batch(list(texts[start:start + self.batch_size]))
            ids = np.array([item.ids for item in batch], dtype=np.int64)
            mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([item.type_ids for item in batch], dtype=np.int64)
            hidden = self._session.run(None, feed)[0]
            vectors.append(pool(hidden, mask, self.pooling))
        return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([f"{self.query_instruction}{text}"])[0].tolist()


class ChromaDefaultEmbedder:
    """
    ChromaDB 默认的 all-MiniLM-L6-v2，接口与 OnnxEmbedder 一致，作为基线。

    本地已有 Chroma 缓存的模型文件时，直接用 OnnxEmbedder 推理（mean 池化、截断 256），
    与 Chroma 自带实现的向量逐维一致（最大误差 < 1e-6），但批处理快得多；没有缓存时退回 Chroma 实现。
    """

    name = CHROMA_DEFAULT
    CACHE_DIR = pathlib.Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"

    def __init__(self) -> None:
        if (self.CACHE_DIR / "model.onnx").exists() and (self.CACHE_DIR / "tokenizer.json").exists():
            self._onnx = OnnxEmbedder(
                CHROMA_DEFAULT, self.CACHE_DIR, pooling="mean", max_length=256,
                tokenizer_file=self.CACHE_DIR / "tokenizer.json", model_file=self.CACHE_DIR / "model.onnx",
            )
            self._ef = None
        else:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._onnx = None
            self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if self._onnx is not None:
            return self._onnx.embed_documents(texts)
        return [list(map(float, vector)) for vector in self._ef(list(texts))]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def load_embedder(name: str, root: Optional[pathlib.Path] = None, use_query_instruction: Optional[bool] = None) -> Any:
    """按名称加载向量模型；use_query_instruction 为 None 时用模型的默认设置。模型文件缺失时给出下载命令。"""
    if name == CHROMA_DEFAULT:
        return ChromaDefaultEmbedder()
    spec = MODEL_SPECS.get(name)
    if spec is None:
        raise ValueError(f"未知向量模型 {name}，可选：{CHROMA_DEFAULT}、{'、'.join(MODEL_SPECS)}")
    path = (root or model_dir()) / name
    missing = [f for f in spec.files if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(f"{path} 缺少 {missing}，先运行：python -m mcp.embeddings download {name}")
    return OnnxEmbedder(
        name=name,
        path=path,
        pooling=spec.pooling,
        query_instruction=spec.query_instruction
        if (spec.use_instruction if use_query_instruction is None else use_query_instruction) else "",
    )


def download(name: str, root: Optional[pathlib.Path] = None) -> pathlib.Path:
    """从 Hugging Face 下载模型文件；网络不通时可设置 HF_ENDPOINT 使用镜像。"""
    from huggingface_hub import hf_hub_download

    spec = MODEL_SPECS[name]
    path = (root or model_dir()) / name
    for filename in spec.files:
        hf_hub_download(spec.repo, filename, local_dir=str(path))
    return path


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "download":
        print(download(sys.argv[2]))
    else:
        print("用法: python -m mcp.embeddings download <模型名>", file=sys.stderr)
        sys.exit(2)
