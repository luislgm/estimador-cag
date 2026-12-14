"""Full-text search on chunks: generated tsvector column + GIN index (session 10).

Lexical branch of hybrid search. ``content_tsv`` is a STORED generated column, so Postgres
recomputes it on every insert/update of ``content``: no trigger to maintain and no way for the
lexical index to drift from the text it indexes. Existing rows are filled when the column is
added.

Text search configuration: ``english``. The exercise statement says the budgets are in
Spanish, but the chunks in this corpus are English ("Cart and checkout service", "Estimated
hours: 140"): the structural chunker renders the budget JSON, whose fields are English. The
``english`` configuration stems ("payments" -> "payment") and drops English stop words, which
is what makes keyword matching work on this text. A ``spanish`` configuration would stem the
English words wrongly. ``simple`` would not stem at all. The configuration is repeated in the
query (``store.TEXT_SEARCH_CONFIG``): both sides must use the same one.

Postgres only, like 0002: the ingestion tests migrate a SQLite database.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-14
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.create_index("ix_chunks_content_tsv", "chunks", ["content_tsv"], postgresql_using="gin")


def downgrade() -> None:
    if not _is_postgres():
        return
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
