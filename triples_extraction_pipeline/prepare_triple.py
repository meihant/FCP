import os
import gzip
import json
import asyncio
import argparse
import pysbd
from tqdm import tqdm
from transformers import AutoTokenizer

from triples_extraction_pipeline.text2fact_high_recall import VLLMBatchGenerator


segmenter = pysbd.Segmenter(language="en", clean=False)


def encode_text(text, tokenizer):
    """Encode text. Inputs: text, tokenizer."""
    return tokenizer.encode(text, add_special_tokens=False)


def get_token_count(text, tokenizer):
    """Get token count. Inputs: text, tokenizer."""
    return len(encode_text(text, tokenizer))


def strip_jsonl_gz_name(file_path):
    """
    fineweb-edu-2013-20-00000.jsonl.gz
    -> fineweb-edu-2013-20-00000
    """
    name = os.path.basename(file_path)

    if name.endswith(".jsonl.gz"):
        return name[:-len(".jsonl.gz")]
    if name.endswith(".json.gz"):
        return name[:-len(".json.gz")]
    if name.endswith(".gz"):
        return name[:-len(".gz")]

    return os.path.splitext(name)[0]


def split_long_sentence_by_tokens(sentence, tokenizer, max_tokens=512):
    """
    If one sentence itself is longer than max_tokens,
    force split it by tokenizer tokens.
    """
    token_ids = encode_text(sentence, tokenizer)

    for i in range(0, len(token_ids), max_tokens):
        sub_ids = token_ids[i: i + max_tokens]
        sub_text = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()

        if sub_text:
            yield sub_text


def chunk_text_by_sentence(text, tokenizer, max_tokens=512):
    """
    Sentence-aware chunking.

    Logic:
    1. If the whole text is short enough, return it directly.
    2. Otherwise split by sentence.
    3. Pack sentences into chunks <= max_tokens.
    4. If a single sentence is still too long, force split by tokens.
    """
    text = text.strip()
    if not text:
        return

    total_len = get_token_count(text, tokenizer)

    if total_len <= max_tokens:
        yield text
        return

    sentences = segmenter.segment(text)

    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        sent_len = get_token_count(sentence, tokenizer)

        # Case 1: a single sentence is longer than max_tokens.
        # Flush current chunk first, then force-split this sentence.
        if sent_len > max_tokens:
            if current_chunk:
                yield " ".join(current_chunk)
                current_chunk = []
                current_length = 0

            for sub_chunk in split_long_sentence_by_tokens(
                sentence,
                tokenizer,
                max_tokens=max_tokens,
            ):
                yield sub_chunk

            continue

        # Case 2: adding this sentence would exceed max_tokens.
        if current_length + sent_len > max_tokens:
            if current_chunk:
                yield " ".join(current_chunk)

            current_chunk = [sentence]
            current_length = sent_len

        # Case 3: safe to append.
        else:
            current_chunk.append(sentence)
            current_length += sent_len

    if current_chunk:
        yield " ".join(current_chunk)


async def run_and_write_batch(
    batch_texts,
    generator,
    fout,
    ferr,
    counters,
):
    """
    Send one batch to vLLM and write results immediately.
    """
    if not batch_texts:
        return

    try:
        batch_results = await generator(batch_texts)

    except Exception as e:
        batch_results = [
            {
                "error": f"batch generation failed: {repr(e)}",
                "text": text,
            }
            for text in batch_texts
        ]

    for res in batch_results:
        if "error" in res:
            ferr.write(json.dumps(res, ensure_ascii=False) + "\n")
            counters["error_number"] += 1

        else:
            # text2fact_high_recall.py already returns "facts" and "text"
            record = {
                "facts": res.get("facts", ""),
                "text": res.get("text", ""),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            counters["success_number"] += 1

    counters["process_number"] += len(batch_results)

    fout.flush()
    ferr.flush()

    print(
        f"Success:{counters['success_number']}, "
        f"Error:{counters['error_number']}, "
        f"Processed chunks:{counters['process_number']}"
    )


async def process_file(
    file_path,
    generator,
    batch_size,
    check_number,
    tokenizer,
    output_file_path,
    error_file_path,
    max_tokens_per_chunk=512,
    overwrite=True,
):
    """
    Streaming version.

    Instead of:
      read all -> chunk all -> generate all

    This does:
      read one line -> chunk -> batch -> generate -> write immediately
    """
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    write_mode = "wt" if overwrite else "at"

    counters = {
        "process_number": 0,
        "success_number": 0,
        "error_number": 0,
    }

    total_docs = 0
    skipped_docs = 0
    total_chunks = 0
    long_docs = 0

    batch = []

    print(f"Reading input file in streaming mode: {file_path}")
    print(f"Output file: {output_file_path}")
    print(f"Error file: {error_file_path}")
    print(f"Max tokens per chunk: {max_tokens_per_chunk}")

    with gzip.open(output_file_path, write_mode, encoding="utf-8") as fout, \
         gzip.open(error_file_path, write_mode, encoding="utf-8") as ferr, \
         gzip.open(file_path, "rt", encoding="utf-8") as fin:

        for line in tqdm(fin, desc="Streaming jsonl.gz"):
            try:
                data = json.loads(line)
                text = data.get("text", "").strip()

                if not text:
                    skipped_docs += 1
                    continue

                total_docs += 1

                text_token_len = get_token_count(text, tokenizer)
                if text_token_len > max_tokens_per_chunk:
                    long_docs += 1

                for chunk in chunk_text_by_sentence(
                    text,
                    tokenizer,
                    max_tokens=max_tokens_per_chunk,
                ):
                    batch.append(chunk)
                    total_chunks += 1

                    if len(batch) >= batch_size:
                        await run_and_write_batch(
                            batch_texts=batch,
                            generator=generator,
                            fout=fout,
                            ferr=ferr,
                            counters=counters,
                        )
                        batch = []

                    if check_number != -1 and total_chunks >= check_number:
                        if batch:
                            await run_and_write_batch(
                                batch_texts=batch,
                                generator=generator,
                                fout=fout,
                                ferr=ferr,
                                counters=counters,
                            )
                            batch = []

                        return {
                            "success_number": counters["success_number"],
                            "error_number": counters["error_number"],
                            "process_number": counters["process_number"],
                            "total_docs": total_docs,
                            "skipped_docs": skipped_docs,
                            "long_docs": long_docs,
                            "total_chunks": total_chunks,
                            "output_file": output_file_path,
                            "error_file": error_file_path,
                        }

            except Exception as e:
                skipped_docs += 1
                continue

        if batch:
            await run_and_write_batch(
                batch_texts=batch,
                generator=generator,
                fout=fout,
                ferr=ferr,
                counters=counters,
            )

    if counters["process_number"] == 0:
        return {
            "error": "no chunks generated after splitting the text",
            "total_docs": total_docs,
            "skipped_docs": skipped_docs,
            "long_docs": long_docs,
            "total_chunks": total_chunks,
        }

    return {
        "success_number": counters["success_number"],
        "error_number": counters["error_number"],
        "process_number": counters["process_number"],
        "total_docs": total_docs,
        "skipped_docs": skipped_docs,
        "long_docs": long_docs,
        "total_chunks": total_chunks,
        "output_file": output_file_path,
        "error_file": error_file_path,
    }


async def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser(
        description="Extract knowledge triples from a specific FineWeb-Edu jsonl.gz file."
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/pretraining",
        help="Directory containing input .jsonl.gz files.",
    )

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help=(
            "Specific input file. Can be either filename under input_dir "
            "or an absolute path."
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/triples",
        help="Directory to save output .jsonl.gz files.",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-8B",
    )

    parser.add_argument(
        "--api_url",
        type=str,
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Number of chunks sent to vLLM per batch.",
    )

    parser.add_argument(
        "--check_number",
        type=int,
        default=2048,
        help="Max chunks to process. Use -1 for all chunks.",
    )

    parser.add_argument(
        "--max_tokens_per_chunk",
        type=int,
        default=512,
        help="Max input text tokens per extraction chunk.",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Maximum generated tokens for each vLLM completion.",
    )

    parser.add_argument(
        "--max_concurrency",
        type=int,
        default=64,
        help="Maximum concurrent HTTP requests to vLLM.",
    )

    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable thinking mode.",
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output instead of overwriting.",
    )

    args = parser.parse_args()

    if os.path.isabs(args.input_file):
        input_file_path = args.input_file
    else:
        input_file_path = os.path.join(args.input_dir, args.input_file)

    if not os.path.exists(input_file_path):
        raise FileNotFoundError(f"Input file not found: {input_file_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    output_stem = strip_jsonl_gz_name(input_file_path)

    output_file_path = os.path.join(
        args.output_dir,
        f"{output_stem}.jsonl.gz",
    )

    error_file_path = os.path.join(
        args.output_dir,
        f"{output_stem}.err.jsonl.gz",
    )

    print("=" * 80)
    print(f"Input file: {input_file_path}")
    print(f"Output file: {output_file_path}")
    print(f"Error file: {error_file_path}")
    print(f"Model: {args.model_name}")
    print(f"API URL: {args.api_url}")
    print(f"Batch size: {args.batch_size}")
    print(f"Check number: {args.check_number}")
    print(f"Max tokens per chunk: {args.max_tokens_per_chunk}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Max concurrency: {args.max_concurrency}")
    print(f"Think mode: {args.think}")
    print(f"Append mode: {args.append}")
    print("=" * 80)

    generator = VLLMBatchGenerator(
        args.api_url,
        args.model_name,
        args.think,
        max_new_tokens=args.max_new_tokens,
        max_concurrency=args.max_concurrency,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )

    file_results = await process_file(
        file_path=input_file_path,
        generator=generator,
        batch_size=args.batch_size,
        check_number=args.check_number,
        tokenizer=tokenizer,
        output_file_path=output_file_path,
        error_file_path=error_file_path,
        max_tokens_per_chunk=args.max_tokens_per_chunk,
        overwrite=not args.append,
    )

    if "error" in file_results:
        print("No output from chunking:")
        print(json.dumps(file_results, indent=2, ensure_ascii=False))
        return

    print("\nFinished.")
    print(json.dumps(file_results, indent=2, ensure_ascii=False))

    print(f"\n[Checking] First 2 outputs from {output_file_path}")
    with gzip.open(output_file_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 2:
                break
            data = json.loads(line)
            print(f"--- Chunk {idx + 1} ---")
            print(json.dumps(data, ensure_ascii=False)[:2000])
            print()


if __name__ == "__main__":
    asyncio.run(main())
