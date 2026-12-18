"""Expose the public TriBIT count and one validated sorted-key specialization."""
from pathlib import Path
import sys
source, output = map(Path,sys.argv[1:])
text = source.read_text()
changes = [('#include <x86intrin.h>  // for __rdtsc()', '// Unused CPU intrinsics removed for NVCC/GCC compatibility.'),
           ('uint32_t count_triangles(std::vector<uint64_t> cols_rows_zipped, uint32_t nnz, Config config, bool print_info)',
            'uint64_t count_triangles(std::vector<uint64_t> cols_rows_zipped, uint32_t nnz, Config config, bool print_info, bool sorted_keys = false)'),
           ('  radix_sort(d_cols_rows_zipped, nnz);\n  nnz = unique(d_cols_rows_zipped, nnz);',
            '  if (!sorted_keys) {\n    radix_sort(d_cols_rows_zipped, nnz);\n    nnz = unique(d_cols_rows_zipped, nnz);\n  }'),
           (': "l"(dA), "l"(dB + 32 * threadIdx.y), "l"(dD + 64 * threadIdx.y)',
            ': "r"((unsigned)__cvta_generic_to_shared(dA)), "r"((unsigned)__cvta_generic_to_shared(dB + 32 * threadIdx.y)), "r"((unsigned)__cvta_generic_to_shared(dD + 64 * threadIdx.y))'),
           ('  return 0;\n}\n\nvoid allocate_memory', '  return triangle_count;\n}\n\nvoid allocate_memory'),
           ('int main(int argc, char* argv[])', 'int upstream_main(int argc, char* argv[])')]
for before,after in changes:
    assert text.count(before) == 1
    text = text.replace(before,after)
output.write_text(text)
