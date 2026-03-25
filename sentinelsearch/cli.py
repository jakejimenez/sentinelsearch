"""Click-based CLI entry point."""

import os
import platform
import subprocess
import sys

import click


def _fmt_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _open_file(path: str) -> None:
    """Open a file with the system's default application."""
    try:
        system = platform.system()
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def _handle_error(e: Exception) -> None:
    """Print a user-friendly error and exit."""
    from .embedder import EmbeddingError, ModelLoadError

    if isinstance(e, ModelLoadError):
        click.secho("Error: " + str(e), fg="red", err=True)
        click.secho(
            "\nMake sure you have enough memory and the model can be downloaded.\n"
            "Run `sentinelsearch init` to validate your setup.",
            fg="yellow",
            err=True,
        )
        raise SystemExit(1)
    if isinstance(e, EmbeddingError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, PermissionError):
        click.secho("Error: " + str(e), fg="red", err=True)
        raise SystemExit(1)
    if isinstance(e, RuntimeError) and "ffmpeg" in str(e).lower():
        click.secho(
            "Error: ffmpeg is not available.\n\n"
            "Install it with one of:\n"
            "  Ubuntu/Debian:  sudo apt install ffmpeg\n"
            "  macOS:          brew install ffmpeg\n"
            "  pip fallback:   pip install imageio-ffmpeg",
            fg="red",
            err=True,
        )
        raise SystemExit(1)
    raise e


@click.group()
def cli():
    """Search video footage using natural language queries (fully local)."""


# -----------------------------------------------------------------------
# init
# -----------------------------------------------------------------------

@cli.command()
def init():
    """Validate local model setup."""
    click.echo("Checking local model setup...")
    click.echo(f"This will download ~18 GB on first run.\n")
    try:
        from .embedder import validate_setup, EMBEDDING_DIM
        validate_setup()
        click.secho(
            f"Setup complete. Model loaded — producing {EMBEDDING_DIM}-dim embeddings.\n"
            "Run `sentinelsearch index <directory>` to get started.",
            fg="green",
        )
    except Exception as e:
        _handle_error(e)


# -----------------------------------------------------------------------
# index
# -----------------------------------------------------------------------

@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=True, dir_okay=True))
@click.option("--chunk-duration", default=30, show_default=True,
              help="Chunk duration in seconds.")
@click.option("--overlap", default=5, show_default=True,
              help="Overlap between chunks in seconds.")
@click.option("--preprocess/--no-preprocess", default=True, show_default=True,
              help="Downscale and reduce frame rate before embedding.")
@click.option("--target-resolution", default=480, show_default=True,
              help="Target video height in pixels for preprocessing.")
@click.option("--target-fps", default=5, show_default=True,
              help="Target frames per second for preprocessing.")
@click.option("--skip-still/--no-skip-still", default=True, show_default=True,
              help="Skip chunks with no meaningful visual change.")
@click.option("--verbose", is_flag=True, help="Show debug info.")
def index(directory, chunk_duration, overlap, preprocess, target_resolution, target_fps, skip_still, verbose):
    """Index mp4 files in DIRECTORY for searching."""
    from .chunker import chunk_video, is_still_frame_chunk, preprocess_chunk, scan_directory
    from .embedder import embed_video_chunk
    from .store import SentinelStore

    try:
        if os.path.isfile(directory):
            videos = [os.path.abspath(directory)]
        else:
            videos = scan_directory(directory)

        if not videos:
            click.echo("No mp4 files found.")
            return

        store = SentinelStore()
        total_files = len(videos)
        new_files = 0
        new_chunks = 0
        skipped_chunks = 0

        if verbose:
            click.echo(f"[verbose] chunk_duration={chunk_duration}s, overlap={overlap}s", err=True)

        for file_idx, video_path in enumerate(videos, 1):
            abs_path = os.path.abspath(video_path)
            basename = os.path.basename(video_path)

            if store.is_indexed(abs_path):
                click.echo(f"Skipping ({file_idx}/{total_files}): {basename} (already indexed)")
                continue

            chunks = chunk_video(abs_path, chunk_duration=chunk_duration, overlap=overlap)
            num_chunks = len(chunks)
            embedded = []

            if verbose:
                click.echo(f"  [verbose] {basename}: duration split into {num_chunks} chunks", err=True)

            for chunk_idx, chunk in enumerate(chunks, 1):
                if skip_still and is_still_frame_chunk(
                    chunk["chunk_path"], verbose=verbose,
                ):
                    click.echo(
                        f"Skipping chunk {chunk_idx}/{num_chunks} (still frame)"
                    )
                    skipped_chunks += 1
                    continue

                click.echo(
                    f"Indexing file {file_idx}/{total_files}: {basename} "
                    f"[chunk {chunk_idx}/{num_chunks}]"
                )

                embed_path = chunk["chunk_path"]
                if preprocess:
                    original_size = os.path.getsize(embed_path)
                    embed_path = preprocess_chunk(
                        embed_path,
                        target_resolution=target_resolution,
                        target_fps=target_fps,
                    )
                    if verbose:
                        new_size = os.path.getsize(embed_path)
                        click.echo(
                            f"    [verbose] preprocess: {original_size / 1024:.0f}KB -> "
                            f"{new_size / 1024:.0f}KB "
                            f"({100 * (1 - new_size / original_size):.0f}% reduction)",
                            err=True,
                        )

                embedding = embed_video_chunk(embed_path, verbose=verbose)
                embedded.append({**chunk, "embedding": embedding})

            if embedded:
                store.add_chunks(embedded)
                new_files += 1
                new_chunks += len(embedded)

        stats = store.get_stats()
        skipped_msg = f" (skipped {skipped_chunks} still)" if skipped_chunks else ""
        click.echo(
            f"\nIndexed {new_chunks} new chunks from {new_files} files{skipped_msg}. "
            f"Total: {stats['total_chunks']} chunks from "
            f"{stats['unique_source_files']} files."
        )

    except Exception as e:
        _handle_error(e)


# -----------------------------------------------------------------------
# search
# -----------------------------------------------------------------------

@cli.command()
@click.argument("query")
@click.option("-n", "--results", "n_results", default=5, show_default=True,
              help="Number of results to return.")
@click.option("-o", "--output-dir", default="~/sentinelsearch_clips", show_default=True,
              help="Directory to save trimmed clips.")
@click.option("--trim/--no-trim", default=True, show_default=True,
              help="Auto-trim the top result.")
@click.option("--verbose", is_flag=True, help="Show debug info.")
def search(query, n_results, output_dir, trim, verbose):
    """Search indexed footage with a natural language QUERY."""
    from .search import search_footage
    from .store import SentinelStore

    output_dir = os.path.expanduser(output_dir)

    try:
        store = SentinelStore()

        if store.get_stats()["total_chunks"] == 0:
            click.echo(
                "No indexed footage found. "
                "Run `sentinelsearch index <directory>` first."
            )
            return

        results = search_footage(query, store, n_results=n_results, verbose=verbose)

        if not results:
            click.echo(
                "No results found.\n\n"
                "Suggestions:\n"
                "  - Try a broader or different query\n"
                "  - Re-index with smaller --chunk-duration for finer granularity\n"
                "  - Check `sentinelsearch stats` to see what's indexed"
            )
            return

        for i, r in enumerate(results, 1):
            basename = os.path.basename(r["source_file"])
            start_str = _fmt_time(r["start_time"])
            end_str = _fmt_time(r["end_time"])
            score = r["similarity_score"]
            if verbose:
                click.echo(
                    f"  #{i} [{score:.6f}] {basename} "
                    f"@ {start_str}-{end_str}"
                )
            else:
                click.echo(
                    f"  #{i} [{score:.2f}] {basename} "
                    f"@ {start_str}-{end_str}"
                )

        if trim:
            from .trimmer import trim_top_result
            clip_path = trim_top_result(results, output_dir)
            click.echo(f"\nSaved clip: {clip_path}")
            _open_file(clip_path)

    except Exception as e:
        _handle_error(e)


# -----------------------------------------------------------------------
# stats
# -----------------------------------------------------------------------

@cli.command()
def stats():
    """Print index statistics."""
    from .store import SentinelStore

    store = SentinelStore()
    s = store.get_stats()

    if s["total_chunks"] == 0:
        click.echo("Index is empty. Run `sentinelsearch index <directory>` first.")
        return

    click.echo(f"Total chunks:  {s['total_chunks']}")
    click.echo(f"Source files:  {s['unique_source_files']}")
    click.echo("\nIndexed files:")
    for f in s["source_files"]:
        click.echo(f"  {f}")
