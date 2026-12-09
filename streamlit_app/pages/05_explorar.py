"""Página Explorar: busca textual, documento, entidade e chunks (§12)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.components.index_stats import render_index_stats
from streamlit_app.formatting import icon_label, normalize, truncate
from streamlit_app.page_common import load_rag
from streamlit_app.services import index_mtime, index_stats
from streamlit_app.settings import MAX_SEARCH_RESULTS
from streamlit_app.state import get_index_dir

st.title(icon_label("explorar", "Explorar"))
st.caption("Somente leitura, para depurar por que uma consulta falhou.")

rag = load_rag()
index_dir = get_index_dir()
if rag is None:
    st.stop()

index = rag.index
stats = index_stats(str(index_dir), index_mtime(index_dir))

tab_search, tab_doc, tab_entity, tab_chunks = st.tabs(
    [
        icon_label("explorar", "Busca"),
        icon_label("documentos", "Documento"),
        icon_label("entidades", "Entidade"),
        icon_label("chunks", "Chunks"),
    ]
)

with tab_search:
    term = st.text_input(
        icon_label("explorar", "Busca textual (títulos e textos)"),
        key="w.exp.search",
        placeholder="Hamlet",
    )
    if term.strip():
        key = normalize(term)
        hits = []
        for doc_idx, doc in enumerate(index.docs):
            haystack = normalize(f"{doc.title}\n{doc.text}")
            count = haystack.count(key)
            if count:
                hits.append(
                    {
                        "doc_idx": doc_idx,
                        "id": doc.id,
                        "título": doc.title or doc.id,
                        "ocorrências": count,
                        "chunks": sum(1 for c in index.chunks if c["doc_idx"] == doc_idx),
                    }
                )
        hits.sort(key=lambda row: row["ocorrências"], reverse=True)
        if len(hits) > MAX_SEARCH_RESULTS:
            st.caption(f"Mostrando os {MAX_SEARCH_RESULTS} primeiros de {len(hits)} resultados.")
            hits = hits[:MAX_SEARCH_RESULTS]
        if hits:
            st.dataframe(
                pd.DataFrame(hits).drop(columns=["doc_idx"]),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Nenhum documento corresponde ao termo.")

with tab_doc:
    doc_options = list(range(len(index.docs)))
    if not doc_options:
        st.info("Nenhum documento no índice.")
    else:
        doc_idx = st.selectbox(
            icon_label("documentos", "Documento"),
            doc_options,
            format_func=lambda i: f"{index.docs[i].title or index.docs[i].id} ({index.docs[i].id})",
            key="w.exp.doc",
        )
        doc = index.docs[doc_idx]
        st.markdown(f"### {doc.title or doc.id}")
        st.caption(f"id: {doc.id} · {len(doc.text)} caracteres")
        if len(doc.text) > 20_000:
            st.caption("Texto truncado em 20.000 caracteres.")
            st.markdown(doc.text[:20_000])
        else:
            st.markdown(doc.text)

        doc_chunks = [(pos, chunk) for pos, chunk in enumerate(index.chunks) if chunk["doc_idx"] == doc_idx]
        st.markdown(f"#### {icon_label('chunks', 'Chunks do documento')} ({len(doc_chunks)})")
        if doc_chunks:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "pos": chunk["pos"],
                            "texto": truncate(chunk["text"], 180),
                            "entidades": " · ".join(
                                index.entity_surfaces.get(eid, str(eid))
                                for eid in chunk.get("entity_ids", [])
                            ),
                        }
                        for _, chunk in doc_chunks
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Este documento não gerou chunks de sentença.")
        with st.expander(icon_label("entidades", "Entidades do documento")):
            if index.A_ed is not None and index.A_ed.shape[1] > doc_idx:
                column = index.A_ed[:, doc_idx]
                entity_ids = column.nonzero()[0].tolist()
                if entity_ids:
                    st.caption(" · ".join(index.entity_surfaces.get(eid, str(eid)) for eid in entity_ids))
                else:
                    st.info("O NER não extraiu nenhuma entidade deste documento.")

with tab_entity:
    entity_ids = sorted(index.entity_surfaces)
    if not entity_ids:
        st.info("Nenhuma entidade no índice.")
    else:
        entity_id = st.selectbox(
            icon_label("entidades", "Entidade"),
            entity_ids,
            format_func=lambda eid: index.entity_surfaces.get(eid, str(eid)),
            key="w.exp.entity",
        )
        surface = index.entity_surfaces.get(entity_id, str(entity_id))
        normalized = next(
            (key for key, value in index.entity_vocab.items() if value == entity_id), "—"
        )
        n_docs = int(index.A_ed[entity_id].nnz) if index.A_ed is not None else 0
        n_chunks = sum(
            1 for chunk in index.chunks if entity_id in chunk.get("entity_ids", [])
        )
        st.markdown(f"### {surface}")
        cols = st.columns(3)
        cols[0].metric("id", entity_id)
        cols[1].metric(icon_label("documentos", "Documentos"), n_docs)
        cols[2].metric(icon_label("chunks", "Chunks"), n_chunks)
        st.caption(f"Chave normalizada: `{normalized}`")
        variants = [s for s in index.entity_surfaces.values() if normalize(s) == normalize(surface)]
        if len(variants) > 1:
            st.warning(
                icon_label(
                    "aviso",
                    "Há mais de uma grafia no corpus; o vocabulário guarda a mais frequente.",
                )
            )

with tab_chunks:
    frame = pd.DataFrame(
        [
            {
                "doc": index.docs[chunk["doc_idx"]].title or index.docs[chunk["doc_idx"]].id,
                "pos": chunk["pos"],
                "texto": truncate(chunk["text"], 200),
                "entidades": " · ".join(
                    index.entity_surfaces.get(eid, str(eid)) for eid in chunk.get("entity_ids", [])
                ),
            }
            for chunk in index.chunks
        ]
    )
    st.dataframe(frame, hide_index=True, height=420, width="stretch")

st.divider()
st.caption(icon_label("info", "Resumo do índice ativo"))
render_index_stats(stats)
