import ast
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

# ---------------------------------------------------------------------------
# 1. Equation-Aware Normalization & Tokenization (Section 3.3)
# ---------------------------------------------------------------------------

SUB_SUP_MAP = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎",
    "0123456789+-=()n0123456789+-=()",
)

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "will", "into", "about", "than", "then", "them", "they",
    "their", "there", "these", "those", "been", "being", "also", "such", "only",
    "other", "some", "more", "most", "very", "each", "between", "through", "during",
    "given", "following", "explain", "describe", "state", "define", "write", "list",
}

NUMERIC_INTENT_RE = re.compile(
    r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?|"
    r"\b(?:calculate|compute|find|determine|solve|evaluate|convert|estimate|"
    r"how\s+many|how\s+much|what\s+is\s+the\s+(?:value|ph|poh|mass|molarity|"
    r"concentration|velocity|speed|acceleration|force|work|power|energy|"
    r"voltage|current|resistance|rate|yield|percent|percentage|emf|potential|"
    r"volume|pressure|temperature|wavelength|frequency|radius|area|sum|limit|"
    r"derivative|integral|probability))\b|"
    r"[=×÷\^√])",
    re.IGNORECASE,
)

EQUATION_SENTENCE_RE = re.compile(
    r"(=|→|⇌|×|÷|\^|√|log|ln|pH|Ka|Kb|Kw|E°|Δ|∑|∫|\d+\s*(?:×\s*10|e[+-]?\d)|"
    r"[⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]|[A-Z][a-z]?\d+)",
)


def tokenize_eq(text: str) -> List[str]:
    """Equation-aware tokenizer: preserves ionic charges and Unicode sub/superscripts."""
    # Rejoin detached trailing charge signs: CH3COO - -> CH3COO-
    cleaned = re.sub(r"([A-Za-z0-9⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]+)\s*([+-])(?=\s|$|[.,;)])", r"\1\2", text)
    raw_tokens = re.findall(r"[A-Za-z0-9⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉°]+(?:[+-](?![A-Za-z0-9]))?", cleaned)
    tokens: List[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if len(low) < 2 and not re.match(r"^[a-z0-9]$", low):
            continue
        if low in STOPWORDS:
            continue
        tokens.append(low)
        # Emit ASCII-folded base stem alongside exact Unicode formula token
        ascii_tok = low.translate(SUB_SUP_MAP)
        if ascii_tok != low:
            tokens.append(ascii_tok)
        # Emit charge-stripped stem so CH3COO- also matches CH3COO
        base = ascii_tok.rstrip("+-")
        if base and base != ascii_tok and len(base) >= 2:
            tokens.append(base)
    return tokens


def extract_subword_features(text: str) -> List[str]:
    """Equation tokens + character 4-grams for alphabetic terms of length >= 5."""
    eq_toks = tokenize_eq(text)
    feats = list(eq_toks)
    for tok in eq_toks:
        if tok.isalpha() and len(tok) >= 5:
            for i in range(len(tok) - 3):
                feats.append("g4:" + tok[i : i + 4])
    return feats


def has_numeric_intent(query: str) -> bool:
    """v2 Upgrade 1: Gates <calc> prompting to prevent conceptual accuracy drop."""
    return bool(NUMERIC_INTENT_RE.search(query))


# ---------------------------------------------------------------------------
# 2. Formula-First Context Compressor (v2 Upgrade 2: <450 chars budget)
# ---------------------------------------------------------------------------

def compress_context(query: str, chunks: List[Dict[str, Any]], max_chars: int = 440) -> str:
    """Strips verbose textbook prose while preserving equations, constants, and definitions."""
    q_terms = set(tokenize_eq(query))
    scored_lines: List[Tuple[float, str, str]] = []

    for rank, ch in enumerate(chunks):
        tag = f"[{ch['subject']} U{ch['unit']} p.{ch.get('page', '?')}]"
        # Split on sentence boundaries or newlines while keeping formulas intact
        parts = re.split(r"(?<=[.!?])\s+|\n+", ch["text"].strip())
        for part in parts:
            sent = part.strip()
            if len(sent) < 12:
                continue
            s_terms = set(tokenize_eq(sent))
            overlap = len(q_terms & s_terms) / max(1, len(q_terms))
            eq_bonus = 0.65 if EQUATION_SENTENCE_RE.search(sent) else 0.0
            rank_bonus = 0.25 / (rank + 1)
            length_penalty = 0.12 if len(sent) > 220 else 0.0
            score = overlap + eq_bonus + rank_bonus - length_penalty
            scored_lines.append((score, tag, sent))

    scored_lines.sort(key=lambda x: x[0], reverse=True)
    selected: List[str] = []
    seen = set()
    used = 0

    for _, tag, sent in scored_lines:
        sig = sent[:48].lower()
        if sig in seen:
            continue
        entry = f"{tag} {sent}"
        if used + len(entry) + 1 > max_chars:
            if not selected:
                selected.append(entry[: max_chars - 3] + "...")
            continue
        selected.append(entry)
        seen.add(sig)
        used += len(entry) + 1
        if used >= max_chars - 30:
            break

    return "\n".join(selected)


# ---------------------------------------------------------------------------
# 3. Unit-Stripping Sandboxed AST Calculator (v2 Upgrade 3: Fixes Case 11)
# ---------------------------------------------------------------------------

SAFE_MATH_FUNCS = {
    "log10": math.log10,
    "log": math.log,
    "ln": math.log,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "abs": abs,
    "pow": pow,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}

SAFE_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: _safe_pow(a, b),
}

SAFE_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _safe_pow(a: float, b: float) -> float:
    if abs(b) > 300:
        raise ValueError("Exponent out of safe range")
    return a**b


def sanitize_calc_expr(raw: str) -> str:
    """Cleans common 1.5B slips: dimensional units, unicode operators, trailing equals."""
    expr = raw.strip().split("=")[-1].strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    # Strip trailing dimensional units & chemical species attached to numbers (Case 11 fix)
    # Does NOT match scientific notation 'e' (e.g. 1.8e-5 remains intact)
    expr = re.sub(
        r"(?<=\d)\s*(?:mol/L|g/mol|m/s\*{0,2}2|m/s|kg|mg|mL|kJ|kPa|atm|mol|cm|mm|km|Hz|Pa|Ω|°C|[gMVLNsJCK])\b"
        r"(?:\s+[A-Z][a-z]?(?:\d*)?)?",
        "",
        expr,
    )
    # Implicit multiplication like 2(3+4) -> 2*(3+4) or )( -> )*(
    expr = re.sub(r"(\d)\s*\(", r"\1*(", expr)
    expr = re.sub(r"\)\s*\(", ")*(", expr)
    return expr.strip()


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in SAFE_CONSTANTS:
        return float(SAFE_CONSTANTS[node.id])
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARYOPS:
        return float(SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BINOPS:
        return float(SAFE_BINOPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_MATH_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return float(SAFE_MATH_FUNCS[node.func.id](*args))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def safe_ast_eval(raw_expr: str) -> Tuple[Optional[float], str, Optional[str]]:
    """Returns (value, cleaned_expr, error_message)."""
    cleaned = sanitize_calc_expr(raw_expr)
    if not cleaned:
        return None, cleaned, "Empty expression"
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_node(tree)
        if math.isnan(val) or math.isinf(val):
            return None, cleaned, "Non-finite result"
        return val, cleaned, None
    except Exception as exc:
        return None, cleaned, str(exc)


def extract_calc_tag(text: str) -> Optional[str]:
    """Extracts <calc>...</calc>, also recovering truncated unclosed <calc> lines."""
    m = re.search(r"<calc>(.*?)</calc>", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    m_open = re.search(r"<calc>([^\n<]{2,120})", text, flags=re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# 4. Equation-Aware Hybrid Retriever + Entropy-Adaptive Unit-RRF (Sections 3.3-3.5)
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    chunks: List[Dict[str, Any]]
    confidence: float
    abstained: bool
    routed_group: str
    entropy_h: float
    t_eff: float
    lambda_eff: float
    latency_ms: float


class EdgeUnitRRFRetriever:
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        max_vocab: int = 4500,
        lsa_dim: int = 32,
        tau: float = 0.5519,
        base_lambda: float = 1.5,
    ):
        self.chunks = chunks
        self.n_docs = len(chunks)
        self.tau = tau
        self.base_lambda = base_lambda
        self.k1 = 1.5
        self.b = 0.75
        self.k0 = 20.0
        self.w_bm, self.w_tf, self.w_ls = 1.5, 1.2, 0.5

        # Anchor each chunk twice with its section title (Section 3.2)
        anchored_texts = [
            f"{c.get('section', '')}. {c.get('section', '')}. {c['text']}" for c in chunks
        ]

        # Build BM25 index
        self.doc_tokens = [tokenize_eq(t) for t in anchored_texts]
        self.doc_lens = np.array([max(1, len(toks)) for toks in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens))
        self.doc_tfs = [Counter(toks) for toks in self.doc_tokens]

        df_bm: Counter = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                df_bm[term] += 1
        self.idf_bm: Dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df_bm.items()
        }

        # Build Sub-Linear Subword TF-IDF matrix (Section 3.3)
        sub_docs = [extract_subword_features(t) for t in anchored_texts]
        df_sub: Counter = Counter()
        for feats in sub_docs:
            for f in set(feats):
                df_sub[f] += 1

        min_df = 2 if self.n_docs >= 20 else 1
        vocab_items = [
            (term, freq) for term, freq in df_sub.items() if freq >= min_df
        ]
        vocab_items.sort(key=lambda x: x[1], reverse=True)
        vocab_items = vocab_items[:max_vocab]
        self.vocab: Dict[str, int] = {term: idx for idx, (term, _) in enumerate(vocab_items)}
        self.idf_sub = np.array(
            [math.log((self.n_docs + 1.0) / (freq + 1.0)) + 1.0 for _, freq in vocab_items],
            dtype=np.float32,
        )

        v_size = max(1, len(self.vocab))
        X = np.zeros((self.n_docs, v_size), dtype=np.float32)
        for i, feats in enumerate(sub_docs):
            counts = Counter(feats)
            for term, cnt in counts.items():
                j = self.vocab.get(term)
                if j is not None:
                    X[i, j] = (1.0 + math.log(cnt)) * self.idf_sub[j]

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.X = X / norms

        # One-pass Randomized SVD / LSA (Halko et al., Section 3.3)
        k_eff = min(lsa_dim, self.n_docs - 1, v_size - 1) if min(self.n_docs, v_size) > 2 else 1
        rng = np.random.default_rng(42)
        omega = rng.standard_normal((v_size, min(v_size, k_eff + 8)), dtype=np.float32)
        Y = self.X @ omega
        Q, _ = np.linalg.qr(Y)
        B = Q.T @ self.X
        U_hat, S, Vt = np.linalg.svd(B, full_matrices=False)
        k_final = min(k_eff, Vt.shape[0])
        self.Vt = Vt[:k_final].astype(np.float32)  # (k, V)
        Z = (Q @ U_hat[:, :k_final]) * S[:k_final]
        z_norms = np.linalg.norm(Z, axis=1, keepdims=True)
        z_norms[z_norms == 0] = 1.0
        self.Z = Z.astype(np.float32) / z_norms

        # Build L2-normalized group centroids (subject + unit pairs, Section 3.4)
        self.doc_groups = [f"{c['subject']}::Unit {c['unit']}" for c in chunks]
        self.groups = sorted(set(self.doc_groups))
        self.group_to_idx = {g: i for i, g in enumerate(self.groups)}
        self.doc_group_ids = np.array([self.group_to_idx[g] for g in self.doc_groups], dtype=np.int32)

        centroids = np.zeros((len(self.groups), v_size), dtype=np.float32)
        for g_idx, g_name in enumerate(self.groups):
            mask = self.doc_group_ids == g_idx
            mean_vec = np.mean(self.X[mask], axis=0)
            norm = np.linalg.norm(mean_vec)
            centroids[g_idx] = mean_vec / norm if norm > 0 else mean_vec
        self.centroids = centroids

    def _bm25_scores(self, q_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        q_counts = Counter(q_tokens)
        for term in q_counts:
            idf = self.idf_bm.get(term)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.doc_tfs):
                tf = tf_map.get(term, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / self.avgdl))
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def _query_tfidf(self, query: str) -> np.ndarray:
        q_vec = np.zeros(self.X.shape[1], dtype=np.float32)
        counts = Counter(extract_subword_features(query))
        for term, cnt in counts.items():
            j = self.vocab.get(term)
            if j is not None:
                q_vec[j] = (1.0 + math.log(cnt)) * self.idf_sub[j]
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec /= norm
        return q_vec

    def search(self, query: str, top_k: int = 3, subject_filter: Optional[str] = None) -> RetrievalResult:
        t0 = time.perf_counter()
        q_tokens = tokenize_eq(query)
        s_bm = self._bm25_scores(q_tokens)
        q_hat = self._query_tfidf(query)
        s_tf = self.X @ q_hat

        # LSA projection
        q_lsa = self.Vt @ q_hat
        q_lsa_norm = np.linalg.norm(q_lsa)
        if q_lsa_norm > 0:
            q_lsa /= q_lsa_norm
        s_ls = self.Z @ q_lsa

        # Optional subject filter
        if subject_filter and subject_filter.lower() != "all":
            mask = np.array(
                [c["subject"].lower() == subject_filter.lower() for c in self.chunks],
                dtype=bool,
            )
            if np.any(mask):
                s_bm = np.where(mask, s_bm, -1.0)
                s_tf = np.where(mask, s_tf, -1.0)
                s_ls = np.where(mask, s_ls, -1.0)

        # Unnormalized confidence gate C(q) (Eq. 6)
        max_bm = float(np.max(s_bm)) if self.n_docs > 0 else 0.0
        max_tf = float(np.max(s_tf)) if self.n_docs > 0 else 0.0
        confidence = 0.65 * (max(0.0, max_bm) / 20.0) + 0.35 * max(0.0, max_tf)

        # Weighted Reciprocal Rank Fusion (Eq. 2)
        r_bm = np.empty(self.n_docs, dtype=np.float32)
        r_tf = np.empty(self.n_docs, dtype=np.float32)
        r_ls = np.empty(self.n_docs, dtype=np.float32)
        r_bm[np.argsort(-s_bm)] = np.arange(1, self.n_docs + 1, dtype=np.float32)
        r_tf[np.argsort(-s_tf)] = np.arange(1, self.n_docs + 1, dtype=np.float32)
        r_ls[np.argsort(-s_ls)] = np.arange(1, self.n_docs + 1, dtype=np.float32)

        rrf = (
            self.w_bm / (self.k0 + r_bm)
            + self.w_tf / (self.k0 + r_tf)
            + self.w_ls / (self.k0 + r_ls)
        )

        # Entropy-Adaptive Unit Routing (Eqs. 3-5)
        G = len(self.groups)
        sigma = self.centroids @ q_hat
        if G > 1:
            shifted = (sigma - float(np.max(sigma))) / 0.08
            p0 = np.exp(shifted)
            p0 /= float(np.sum(p0))
            entropy_h = float(-np.sum(p0 * np.log(p0 + 1e-12)) / math.log(G))
            entropy_h = max(0.0, min(1.0, entropy_h))
        else:
            entropy_h = 0.0

        t_eff = 0.08 + 0.42 * entropy_h
        lambda_eff = self.base_lambda * ((1.0 - entropy_h) ** 2)
        shifted_eff = (sigma - float(np.max(sigma))) / t_eff
        p_eff = np.exp(shifted_eff)
        p_eff /= float(np.sum(p_eff))

        doc_boost = 1.0 + lambda_eff * p_eff[self.doc_group_ids]
        final_scores = doc_boost * rrf

        top_idx = np.argsort(-final_scores)[:top_k]
        results = []
        for idx in top_idx:
            c = dict(self.chunks[int(idx)])
            c["score"] = round(float(final_scores[int(idx)]), 4)
            results.append(c)

        routed_group = self.groups[int(np.argmax(p_eff))]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Calibrate tau slightly lower only when running on tiny built-in seed corpus
        effective_tau = self.tau if self.n_docs >= 100 else 0.16

        return RetrievalResult(
            chunks=results,
            confidence=round(confidence, 4),
            abstained=confidence < effective_tau,
            routed_group=routed_group,
            entropy_h=round(entropy_h, 4),
            t_eff=round(t_eff, 4),
            lambda_eff=round(lambda_eff, 4),
            latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------------------------
# 5. v2 Tutor Orchestrator (Gated RAG + Formula Compressor + AST + llama.cpp)
# ---------------------------------------------------------------------------

class OfflineTutorV2:
    def __init__(self, retriever: EdgeUnitRRFRetriever, llm_url: str = "http://127.0.0.1:8080/v1/chat/completions"):
        self.retriever = retriever
        self.llm_url = llm_url

    async def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 320) -> Optional[str]:
        payload = {
            "model": "qwen2.5-1.5b-instruct",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(self.llm_url, json=payload)
                r.raise_for_status()
                data = r.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    async def answer(self, query: str, subject: Optional[str] = None, use_llm: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ret = self.retriever.search(query, top_k=3, subject_filter=subject)

        if ret.abstained:
            return {
                "answer": (
                    "Out of syllabus scope. I did not find strong textbook evidence in the indexed "
                    "Ethiopian Natural Science curriculum for this question. Try specifying the Grade 12 "
                    "Chemistry, Physics, Biology, or Mathematics topic."
                ),
                "mode": "confidence_gate_abstain",
                "abstained": True,
                "numeric_intent": False,
                "calc_expr": None,
                "calc_value": None,
                "compressed_context": "",
                "citations": [],
                "metrics": {
                    "confidence": ret.confidence,
                    "routed_group": ret.routed_group,
                    "entropy_h": ret.entropy_h,
                    "retrieval_ms": ret.latency_ms,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        compressed = compress_context(query, ret.chunks, max_chars=440)
        is_numeric = has_numeric_intent(query)
        calc_expr_clean = None
        calc_val = None
        llm_answer = None
        mode = "retrieval_only"

        if use_llm:
            if is_numeric:
                # Pass 1: Formula + Substitution + Pure Numeric <calc>
                sys_p1 = (
                    "You are an Ethiopian Grade 12 Natural Science tutor. Use ONLY the textbook context. "
                    "Follow this exact 3-line format:\n"
                    "Formula: <governing equation>\n"
                    "Substitution: <numbers plugged in>\n"
                    "<calc>pure Python math expression with NO units</calc>"
                )
                usr_p1 = f"Textbook Context:\n{compressed}\n\nQuestion: {query}"
                pass1 = await self._call_llm(sys_p1, usr_p1, max_tokens=220)

                if pass1:
                    raw_expr = extract_calc_tag(pass1)
                    if raw_expr:
                        val, cleaned, err = safe_ast_eval(raw_expr)
                        calc_expr_clean = cleaned
                        if err is None and val is not None:
                            calc_val = round(val, 6)
                            # Pass 2: Format verified answer with textbook citation and units
                            sys_p2 = (
                                "You are an Ethiopian Grade 12 Science tutor. Present a clear, concise "
                                "step-by-step solution using the EXACT verified calculator result provided. "
                                "Include proper scientific units and cite the textbook unit."
                            )
                            usr_p2 = (
                                f"Question: {query}\n"
                                f"Context: {compressed}\n"
                                f"Draft setup:\n{pass1}\n"
                                f"Verified AST Python calculation: {cleaned} = {calc_val}"
                            )
                            pass2 = await self._call_llm(sys_p2, usr_p2, max_tokens=260)
                            llm_answer = pass2 or f"{pass1}\n\nVerified Result: {calc_val}"
                            mode = "llm_rag_ast_v2"
                        else:
                            llm_answer = pass1
                            mode = "llm_rag_numeric_no_ast"
                    else:
                        llm_answer = pass1
                        mode = "llm_rag_numeric_no_tag"
            else:
                # Conceptual query bypasses <calc> completely (100% conceptual retention)
                sys_c = (
                    "You are an Ethiopian Grade 12 Natural Science tutor. Answer the conceptual question "
                    "clearly in 3 to 5 sentences using ONLY the provided textbook context. Do not invent facts. "
                    "Cite the textbook subject and unit."
                )
                usr_c = f"Textbook Context:\n{compressed}\n\nQuestion: {query}"
                llm_answer = await self._call_llm(sys_c, usr_c, max_tokens=260)
                if llm_answer:
                    mode = "llm_rag_conceptual_v2"

        if not llm_answer:
            # Instant deterministic fallback when llama-server is offline or paused
            lines = [f"Grounded Textbook Excerpts ({ret.routed_group}):", compressed]
            llm_answer = "\n\n".join(lines)
            mode = "instant_textbook_rag"

        citations = [
            {
                "subject": c["subject"],
                "unit": c["unit"],
                "section": c.get("section", ""),
                "page": c.get("page", ""),
                "score": c["score"],
                "text": c["text"],
            }
            for c in ret.chunks
        ]

        return {
            "answer": llm_answer,
            "mode": mode,
            "abstained": False,
            "numeric_intent": is_numeric,
            "calc_expr": calc_expr_clean,
            "calc_value": calc_val,
            "compressed_context": compressed,
            "citations": citations,
            "metrics": {
                "confidence": ret.confidence,
                "routed_group": ret.routed_group,
                "entropy_h": ret.entropy_h,
                "retrieval_ms": ret.latency_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


# ---------------------------------------------------------------------------
# 6. Corpus Loader (Auto-loads your full chunks.json or built-in G12 Seed)
# ---------------------------------------------------------------------------

BUILTIN_SEED_CHUNKS: List[Dict[str, Any]] = [
    {
        "id": "chem_u1_1", "subject": "Chemistry", "unit": 1, "page": 24,
        "section": "1.3 Weak Acids, Ka, and pH Calculations",
        "text": (
            "Acetic acid (CH₃COOH) is a weak monoprotic acid that ionizes partially in water: "
            "CH₃COOH(aq) + H₂O(l) ⇌ H₃O⁺(aq) + CH₃COO⁻(aq). Its acid ionization constant at 25°C is "
            "Ka = [H₃O⁺][CH₃COO⁻] / [CH₃COOH] = 1.8 × 10⁻⁵. For a weak acid of initial concentration C "
            "where Ka << C, [H₃O⁺] = sqrt(Ka × C), pH = -log10([H₃O⁺]), and percent ionization = ([H₃O⁺] / C) × 100%."
        ),
    },
    {
        "id": "chem_u1_2", "subject": "Chemistry", "unit": 1, "page": 38,
        "section": "1.5 Buffer Solutions and Henderson-Hasselbalch Equation",
        "text": (
            "A buffer solution resists changes in pH upon addition of small amounts of acid or base. "
            "For an acidic buffer containing weak acid HA and conjugate base A⁻ (such as CH₃COOH and CH₃COONa), "
            "the Henderson-Hasselbalch equation is pH = pKa + log10([A⁻]/[HA]), where pKa = -log10(Ka)."
        ),
    },
    {
        "id": "chem_u2_1", "subject": "Chemistry", "unit": 2, "page": 89,
        "section": "2.2 Galvanic Cells and Standard Cell Potential",
        "text": (
            "In a galvanic (voltaic) cell, spontaneous redox reactions generate electrical energy. "
            "Oxidation occurs at the anode and reduction occurs at the cathode. The standard cell potential is "
            "E°cell = E°cathode - E°anode. For example, combining Zn²⁺/Zn (E° = -0.76 V) with Cu²⁺/Cu (E° = +0.34 V) "
            "gives E°cell = 0.34 - (-0.76) = 1.10 V. A positive E°cell indicates a spontaneous reaction."
        ),
    },
    {
        "id": "chem_u2_2", "subject": "Chemistry", "unit": 2, "page": 102,
        "section": "2.4 Faraday's Laws of Electrolysis",
        "text": (
            "Faraday's first law states that the mass m of substance deposited or liberated at an electrode is "
            "proportional to electric charge Q = I × t. Using Faraday's constant F = 96500 C/mol, molar mass M, "
            "and number of electrons transferred n: m = (Q × M) / (n × F) = (I × t × M) / (n × 96500). "
            "For Al³⁺ + 3e⁻ → Al, n = 3 and M = 27 g/mol."
        ),
    },
    {
        "id": "phys_u1_1", "subject": "Physics", "unit": 1, "page": 19,
        "section": "1.2 Projectile Motion and Kinematics",
        "text": (
            "A projectile launched at initial speed v₀ and angle θ above the horizontal follows a parabolic path "
            "under gravity g = 9.8 m/s² (or 10 m/s²). Horizontal velocity vx = v₀ cos(θ) is constant. "
            "Time of flight T = (2 × v₀ × sin(θ)) / g, maximum height H = (v₀² × sin²(θ)) / (2 × g), "
            "and horizontal range R = (v₀² × sin(2θ)) / g."
        ),
    },
    {
        "id": "phys_u2_1", "subject": "Physics", "unit": 2, "page": 64,
        "section": "2.3 Rotational Dynamics and Moment of Inertia",
        "text": (
            "Torque τ equals the rate of change of angular momentum and satisfies τ = I × α, where I is the "
            "moment of inertia and α is angular acceleration. Rotational kinetic energy is KE_rot = 0.5 × I × ω². "
            "For a solid sphere I = (2/5)MR²; for a solid cylinder or disk I = (1/2)MR²."
        ),
    },
    {
        "id": "phys_u4_1", "subject": "Physics", "unit": 4, "page": 131,
        "section": "4.2 Faraday's Law of Electromagnetic Induction",
        "text": (
            "An electromotive force (emf) is induced in a loop whenever magnetic flux Φ = B × A × cos(θ) changes "
            "with time. Faraday's law gives ε = -N × (ΔΦ / Δt), where N is the number of turns. Lenz's law states "
            "that the induced current opposes the change in magnetic flux that produced it."
        ),
    },
    {
        "id": "bio_u1_1", "subject": "Biology", "unit": 1, "page": 18,
        "section": "1.2 Microorganisms, Bacteria, and Binary Fission",
        "text": (
            "Bacteria are prokaryotic unicellular microorganisms lacking a membrane-bound nucleus. They reproduce "
            "asexually by binary fission, where population grows exponentially as N = N₀ × 2ⁿ after n generations. "
            "Gram-positive bacteria possess a thick peptidoglycan cell wall and stain purple, whereas Gram-negative "
            "bacteria have a thin peptidoglycan layer plus an outer lipopolysaccharide membrane and stain pink."
        ),
    },
    {
        "id": "bio_u3_1", "subject": "Biology", "unit": 3, "page": 142,
        "section": "3.2 Photosynthesis: Light-Dependent Reactions and Calvin Cycle",
        "text": (
            "Photosynthesis converts solar energy into chemical energy: 6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂. "
            "Light-dependent reactions occur in thylakoid membranes, splitting water (photolysis) to release O₂ "
            "and produce ATP and NADPH. The light-independent Calvin cycle occurs in the chloroplast stroma, "
            "where RuBisCO fixes CO₂ into 3-phosphoglycerate to synthesize glucose."
        ),
    },
    {
        "id": "bio_u4_1", "subject": "Biology", "unit": 4, "page": 205,
        "section": "4.3 Evolution and Hardy-Weinberg Equilibrium",
        "text": (
            "In a large, randomly mating population with no mutation, migration, or natural selection, allele "
            "frequencies remain constant: p + q = 1 and genotype frequencies satisfy p² + 2pq + q² = 1, where "
            "p² is homozygous dominant frequency, 2pq is heterozygous frequency, and q² is homozygous recessive frequency."
        ),
    },
    {
        "id": "math_u1_1", "subject": "Mathematics", "unit": 1, "page": 28,
        "section": "1.2 Arithmetic and Geometric Sequences and Series",
        "text": (
            "An arithmetic sequence has nth term aₙ = a₁ + (n - 1)d and sum Sₙ = (n/2)(2a₁ + (n - 1)d). "
            "A geometric sequence has nth term aₙ = a₁ × r^(n-1) and partial sum Sₙ = a₁(1 - rⁿ)/(1 - r) for r ≠ 1. "
            "If |r| < 1, the infinite geometric series converges to S∞ = a₁ / (1 - r)."
        ),
    },
    {
        "id": "math_u2_1", "subject": "Mathematics", "unit": 2, "page": 112,
        "section": "2.3 Derivatives, Chain Rule, and Optimization",
        "text": (
            "The derivative f'(x) measures the instantaneous rate of change and slope of the tangent line. "
            "Power rule: d/dx(xⁿ) = n × x^(n-1). Product rule: (fg)' = f'g + fg'. Chain rule: d/dx[f(g(x))] = f'(g(x))g'(x). "
            "Local extrema occur at critical points where f'(x) = 0 or f'(x) is undefined."
        ),
    },
    {
        "id": "math_u5_1", "subject": "Mathematics", "unit": 5, "page": 304,
        "section": "5.1 Compound Interest and Exponential Growth",
        "text": (
            "For principal P invested at annual interest rate r compounded n times per year for t years, "
            "the accumulated amount is A = P × (1 + r/n)^(n × t). Under continuous compounding, A = P × exp(r × t). "
            "Doubling time for continuous growth rate r is t = ln(2) / r."
        ),
    },
]


def load_chunks(corpus_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads your exported ethiopia-offline-rag chunks.json if present, else uses built-in seed."""
    candidate = Path(corpus_path or os.getenv("CORPUS_JSON", "chunks.json"))
    if candidate.exists():
        raw = json.loads(candidate.read_text(encoding="utf-8"))
        items = raw.get("chunks", raw) if isinstance(raw, dict) else raw
        normalized = []
        for i, c in enumerate(items):
            normalized.append({
                "id": str(c.get("id", f"chunk_{i}")),
                "subject": str(c.get("subject", "Science")),
                "unit": int(c.get("unit", 1)),
                "page": c.get("page", ""),
                "section": str(c.get("section", c.get("title", "Lesson"))),
                "text": str(c.get("text", c.get("content", ""))),
            })
        if normalized:
            return normalized
    return BUILTIN_SEED_CHUNKS
