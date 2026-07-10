/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1566
 * Dataset record id: teacher::codenet_37d74d6ab3021b83_variant_b::grounded_direct_v1
 * sample_id: codenet_37d74d6ab3021b83_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void build_two_hop_support_map(int nodes, const unsigned char digraph[nodes][nodes], int support[nodes][nodes]) {
    int src, mid, dst, block;

    for (src = 0; src < nodes; ++src) {
        int *row_out = support[src];
        for (dst = 0; dst < nodes; ++dst) {
            row_out[dst] = 0;
        }
    }

    for (block = 0; block < nodes; block += 8) {
        int block_end = block + 8;
        if (block_end > nodes) {
            block_end = nodes;
        }

        for (mid = block; mid < block_end; ++mid) {
            const unsigned char *mid_row = digraph[mid];
            for (src = 0; src < nodes; ++src) {
                if (!digraph[src][mid]) {
                    continue;
                }
                int *row_out = support[src];
                for (dst = 0; dst < nodes; ++dst) {
                    row_out[dst] += (int)mid_row[dst];
                }
            }
        }
    }

    for (src = 0; src < nodes; ++src) {
        int *row_out = support[src];
        for (dst = 0; dst < nodes; ++dst) {
            if (src == dst) {
                row_out[dst] = 0;
                continue;
            }
            if (digraph[src][dst]) {
                row_out[dst] += 2;
            } else if (row_out[dst] > 0) {
                row_out[dst] = 1 + (row_out[dst] > 3);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_two_hop_support_map(int nodes, const unsigned char digraph[nodes][nodes], int support[nodes][nodes])
{
    int src, mid, dst, block;

    for (src = 0; src < nodes; ++src) {
        int *row_out = support[src];
        int d = 0;
        while (d < nodes) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nodes - d));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&row_out[d], vzero, vl);
            d += (int)vl;
        }
    }

    for (block = 0; block < nodes; block += 8) {
        int block_end = block + 8;
        if (block_end > nodes) {
            block_end = nodes;
        }

        for (mid = block; mid < block_end; ++mid) {
            const unsigned char *mid_row = digraph[mid];
            for (src = 0; src < nodes; ++src) {
                if (!digraph[src][mid]) {
                    continue;
                }
                int *row_out = support[src];
                int d = 0;
                while (d < nodes) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(nodes - d));
                    const vint32m1_t vdst =
                        __riscv_vle32_v_i32m1((const int32_t *)&row_out[d], vl);
                    const vuint8mf4_t v8 = __riscv_vle8_v_u8mf4(mid_row + d, vl);
                    const vuint32m1_t v32 = __riscv_vzext_vf4_u32m1(v8, vl);
                    const vint32m1_t vadd = __riscv_vreinterpret_v_u32m1_i32m1(v32);
                    __riscv_vse32_v_i32m1((int32_t *)&row_out[d],
                                          __riscv_vadd_vv_i32m1(vdst, vadd, vl), vl);
                    d += (int)vl;
                }
            }
        }
    }

    for (src = 0; src < nodes; ++src) {
        int *row_out = support[src];
        for (dst = 0; dst < nodes; ++dst) {
            if (src == dst) {
                row_out[dst] = 0;
                continue;
            }
            if (digraph[src][dst]) {
                row_out[dst] += 2;
            } else if (row_out[dst] > 0) {
                row_out[dst] = 1 + (row_out[dst] > 3);
            }
        }
    }
}
