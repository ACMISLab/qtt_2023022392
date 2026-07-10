/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7059
 * Dataset record id: teacher::codenet_bc6b66254024760d_variant_b::grounded_direct_v1
 * sample_id: codenet_bc6b66254024760d_variant_b
 * split: val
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
unsigned long long accumulate_block_hamming_cost(const unsigned int *mat_a, const unsigned int *mat_b, int rows, int cols, int stride)
{
    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    const int total_bits = (int)(sizeof(unsigned int) * 8u);
    unsigned long long total_cost = 0ULL;

    for (int r = 0; r < rows; r += 2) {
        for (int c = 0; c < cols; c += 2) {
            unsigned long long patch_cost = 0ULL;
            int patch_elems = 0;

            for (int dr = 0; dr < 2 && (r + dr) < rows; ++dr) {
                int row_base = (r + dr) * stride + c;

                for (int dc = 0; dc < 2 && (c + dc) < cols; ++dc) {
                    int idx = row_base + dc;
                    unsigned int diff = mat_a[idx] ^ mat_b[idx];
                    unsigned int bit_count = 0u;

                    for (int b = 0; b < total_bits; ++b) {
                        bit_count += (diff >> b) & 1u;
                    }

                    patch_cost += (unsigned long long)bit_count;
                    ++patch_elems;

                    if ((c + dc + 1) < cols) {
                        unsigned int grad_a = mat_a[idx] ^ mat_a[idx + 1];
                        unsigned int grad_b = mat_b[idx] ^ mat_b[idx + 1];
                        unsigned int edge_diff = grad_a ^ grad_b;
                        unsigned int edge_bits = 0u;

                        for (int b = 0; b < total_bits; ++b) {
                            edge_bits += (edge_diff >> b) & 1u;
                        }

                        patch_cost += (unsigned long long)edge_bits;
                    }

                    if ((r + dr + 1) < rows) {
                        int down_idx = idx + stride;
                        unsigned int grad_a = mat_a[idx] ^ mat_a[down_idx];
                        unsigned int grad_b = mat_b[idx] ^ mat_b[down_idx];
                        unsigned int edge_diff = grad_a ^ grad_b;
                        unsigned int edge_bits = 0u;

                        for (int b = 0; b < total_bits; ++b) {
                            edge_bits += (edge_diff >> b) & 1u;
                        }

                        patch_cost += (unsigned long long)edge_bits;
                    }
                }
            }

            total_cost += patch_cost * (unsigned long long)patch_elems;
        }
    }

    return total_cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

unsigned long long accumulate_block_hamming_cost(const unsigned int *mat_a,
                                                const unsigned int *mat_b,
                                                int rows,
                                                int cols,
                                                int stride)
{
    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0ULL;
    }

    const int rows_full = rows & ~1;
    const int cols_full = cols & ~1;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);
    uint64_t sum_extra = 0ULL;

    if (rows_full > 0 && cols_full > 0) {
        const int right_len = (cols_full == cols) ? (cols - 1) : cols_full;

        for (int r = 0; r < rows_full; ++r) {
            const uint32_t *a_row = (const uint32_t *)mat_a + (size_t)r * (size_t)stride;
            const uint32_t *b_row = (const uint32_t *)mat_b + (size_t)r * (size_t)stride;
            const int has_down = (r + 1 < rows);
            const uint32_t *a_down = has_down ? (a_row + (size_t)stride) : 0;
            const uint32_t *b_down = has_down ? (b_row + (size_t)stride) : 0;

            for (int c = 0; c < right_len; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right_len - c));

                vuint32m1_t a0 = __riscv_vle32_v_u32m1(a_row + c, vl);
                vuint32m1_t b0 = __riscv_vle32_v_u32m1(b_row + c, vl);
                vuint32m1_t diff = __riscv_vxor_vv_u32m1(a0, b0, vl);

                vuint32m1_t pc_diff = diff;
                vuint32m1_t t = __riscv_vsrl_vx_u32m1(pc_diff, 1, vl);
                t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
                pc_diff = __riscv_vsub_vv_u32m1(pc_diff, t, vl);
                vuint32m1_t pc1 = __riscv_vand_vx_u32m1(pc_diff, 0x33333333u, vl);
                vuint32m1_t pc2 = __riscv_vsrl_vx_u32m1(pc_diff, 2, vl);
                pc2 = __riscv_vand_vx_u32m1(pc2, 0x33333333u, vl);
                pc_diff = __riscv_vadd_vv_u32m1(pc1, pc2, vl);
                t = __riscv_vsrl_vx_u32m1(pc_diff, 4, vl);
                pc_diff = __riscv_vadd_vv_u32m1(pc_diff, t, vl);
                pc_diff = __riscv_vand_vx_u32m1(pc_diff, 0x0F0F0F0Fu, vl);
                t = __riscv_vsrl_vx_u32m1(pc_diff, 8, vl);
                pc_diff = __riscv_vadd_vv_u32m1(pc_diff, t, vl);
                t = __riscv_vsrl_vx_u32m1(pc_diff, 16, vl);
                pc_diff = __riscv_vadd_vv_u32m1(pc_diff, t, vl);
                pc_diff = __riscv_vand_vx_u32m1(pc_diff, 0x3Fu, vl);

                vuint32m1_t a1 = __riscv_vle32_v_u32m1(a_row + c + 1, vl);
                vuint32m1_t b1 = __riscv_vle32_v_u32m1(b_row + c + 1, vl);
                vuint32m1_t grad_a = __riscv_vxor_vv_u32m1(a0, a1, vl);
                vuint32m1_t grad_b = __riscv_vxor_vv_u32m1(b0, b1, vl);
                vuint32m1_t edge = __riscv_vxor_vv_u32m1(grad_a, grad_b, vl);

                vuint32m1_t pc_right = edge;
                t = __riscv_vsrl_vx_u32m1(pc_right, 1, vl);
                t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
                pc_right = __riscv_vsub_vv_u32m1(pc_right, t, vl);
                pc1 = __riscv_vand_vx_u32m1(pc_right, 0x33333333u, vl);
                pc2 = __riscv_vsrl_vx_u32m1(pc_right, 2, vl);
                pc2 = __riscv_vand_vx_u32m1(pc2, 0x33333333u, vl);
                pc_right = __riscv_vadd_vv_u32m1(pc1, pc2, vl);
                t = __riscv_vsrl_vx_u32m1(pc_right, 4, vl);
                pc_right = __riscv_vadd_vv_u32m1(pc_right, t, vl);
                pc_right = __riscv_vand_vx_u32m1(pc_right, 0x0F0F0F0Fu, vl);
                t = __riscv_vsrl_vx_u32m1(pc_right, 8, vl);
                pc_right = __riscv_vadd_vv_u32m1(pc_right, t, vl);
                t = __riscv_vsrl_vx_u32m1(pc_right, 16, vl);
                pc_right = __riscv_vadd_vv_u32m1(pc_right, t, vl);
                pc_right = __riscv_vand_vx_u32m1(pc_right, 0x3Fu, vl);

                vuint32m1_t pc_down = __riscv_vmv_v_x_u32m1(0, vl);
                if (has_down) {
                    vuint32m1_t ad = __riscv_vle32_v_u32m1(a_down + c, vl);
                    vuint32m1_t bd = __riscv_vle32_v_u32m1(b_down + c, vl);
                    grad_a = __riscv_vxor_vv_u32m1(a0, ad, vl);
                    grad_b = __riscv_vxor_vv_u32m1(b0, bd, vl);
                    edge = __riscv_vxor_vv_u32m1(grad_a, grad_b, vl);

                    pc_down = edge;
                    t = __riscv_vsrl_vx_u32m1(pc_down, 1, vl);
                    t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
                    pc_down = __riscv_vsub_vv_u32m1(pc_down, t, vl);
                    pc1 = __riscv_vand_vx_u32m1(pc_down, 0x33333333u, vl);
                    pc2 = __riscv_vsrl_vx_u32m1(pc_down, 2, vl);
                    pc2 = __riscv_vand_vx_u32m1(pc2, 0x33333333u, vl);
                    pc_down = __riscv_vadd_vv_u32m1(pc1, pc2, vl);
                    t = __riscv_vsrl_vx_u32m1(pc_down, 4, vl);
                    pc_down = __riscv_vadd_vv_u32m1(pc_down, t, vl);
                    pc_down = __riscv_vand_vx_u32m1(pc_down, 0x0F0F0F0Fu, vl);
                    t = __riscv_vsrl_vx_u32m1(pc_down, 8, vl);
                    pc_down = __riscv_vadd_vv_u32m1(pc_down, t, vl);
                    t = __riscv_vsrl_vx_u32m1(pc_down, 16, vl);
                    pc_down = __riscv_vadd_vv_u32m1(pc_down, t, vl);
                    pc_down = __riscv_vand_vx_u32m1(pc_down, 0x3Fu, vl);
                }

                vuint32m1_t sum = __riscv_vadd_vv_u32m1(pc_diff, pc_right, vl);
                sum = __riscv_vadd_vv_u32m1(sum, pc_down, vl);

                vuint64m2_t sum64 = __riscv_vwaddu_vx_u64m2(sum, 0, vl);
                vacc = __riscv_vadd_vv_u64m2(vacc, sum64, vl);

                c += (int)vl;
            }

            if (cols_full == cols) {
                const int c = cols - 1;
                uint64_t cost = (uint64_t)__builtin_popcount(a_row[c] ^ b_row[c]);
                if (has_down) {
                    cost += (uint64_t)__builtin_popcount((a_row[c] ^ a_down[c]) ^ (b_row[c] ^ b_down[c]));
                }
                sum_extra += cost;
            }
        }
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
    uint64_t sum_vec_buf[1];
    __riscv_vse64_v_u64m1(sum_vec_buf, vred, 1);

    unsigned long long total_cost = (unsigned long long)((sum_vec_buf[0] + sum_extra) * 4ULL);

    const int total_bits = 32;
    for (int r = 0; r < rows; r += 2) {
        for (int c = 0; c < cols; c += 2) {
            if ((r + 1) < rows && (c + 1) < cols) {
                continue;
            }

            unsigned long long patch_cost = 0ULL;
            int patch_elems = 0;

            for (int dr = 0; dr < 2 && (r + dr) < rows; ++dr) {
                int row_base = (r + dr) * stride + c;

                for (int dc = 0; dc < 2 && (c + dc) < cols; ++dc) {
                    int idx = row_base + dc;
                    unsigned int diff = mat_a[idx] ^ mat_b[idx];
                    unsigned int bit_count = 0u;

                    for (int b = 0; b < total_bits; ++b) {
                        bit_count += (diff >> b) & 1u;
                    }

                    patch_cost += (unsigned long long)bit_count;
                    ++patch_elems;

                    if ((c + dc + 1) < cols) {
                        unsigned int grad_a = mat_a[idx] ^ mat_a[idx + 1];
                        unsigned int grad_b = mat_b[idx] ^ mat_b[idx + 1];
                        unsigned int edge_diff = grad_a ^ grad_b;
                        unsigned int edge_bits = 0u;

                        for (int b = 0; b < total_bits; ++b) {
                            edge_bits += (edge_diff >> b) & 1u;
                        }

                        patch_cost += (unsigned long long)edge_bits;
                    }

                    if ((r + dr + 1) < rows) {
                        int down_idx = idx + stride;
                        unsigned int grad_a = mat_a[idx] ^ mat_a[down_idx];
                        unsigned int grad_b = mat_b[idx] ^ mat_b[down_idx];
                        unsigned int edge_diff = grad_a ^ grad_b;
                        unsigned int edge_bits = 0u;

                        for (int b = 0; b < total_bits; ++b) {
                            edge_bits += (edge_diff >> b) & 1u;
                        }

                        patch_cost += (unsigned long long)edge_bits;
                    }
                }
            }

            total_cost += patch_cost * (unsigned long long)patch_elems;
        }
    }

    return total_cost;
}
