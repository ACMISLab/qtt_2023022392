/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0590
 * Dataset record id: teacher::codenet_229befd3c0969c28_variant_b::minimal_main_loop_v1
 * sample_id: codenet_229befd3c0969c28_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void bitcount_gated_neighborhood_sum(const int *matrix, int rows, int cols, int target_bits, int *out) {
    int r, c, j, dr, dc;
    if (!matrix || !out || rows <= 0 || cols <= 0 || target_bits < 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            long long v = (long long)matrix[idx];
            unsigned long long kep = (v < 0) ? (unsigned long long)(-v) : (unsigned long long)v;
            int bit[64];
            int count = 0;

            for (j = 0; j < 64; ++j) {
                bit[j] = 0;
            }

            for (j = 0; j < 64; ++j) {
                if (kep > 0ULL) {
                    bit[j] = (int)(kep % 2ULL);
                    kep /= 2ULL;
                } else {
                    break;
                }
            }

            for (j = 0; j < 64; ++j) {
                if (bit[j] == 1) {
                    ++count;
                }
            }

            if (count == target_bits) {
                int local_sum = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += matrix[rr * cols + cc];
                    }
                }
                out[idx] = local_sum;
            } else {
                out[idx] = matrix[idx];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bitcount_gated_neighborhood_sum(const int *matrix, int rows, int cols, int target_bits, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || target_bits < 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                long long v = (long long)matrix[idx];
                unsigned long long kep = (v < 0) ? (unsigned long long)(-v) : (unsigned long long)v;
                int count = __builtin_popcountll(kep);

                if (count == target_bits) {
                    int local_sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += matrix[rr * cols + cc];
                        }
                    }
                    out[idx] = local_sum;
                } else {
                    out[idx] = matrix[idx];
                }
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;

        if (r == 0 || r + 1 == rows) {
            for (int c = 0; c < cols; ++c) {
                int idx = base + c;
                long long v = (long long)matrix[idx];
                unsigned long long kep = (v < 0) ? (unsigned long long)(-v) : (unsigned long long)v;
                int count = __builtin_popcountll(kep);

                if (count == target_bits) {
                    int local_sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local_sum += matrix[rr * cols + cc];
                        }
                    }
                    out[idx] = local_sum;
                } else {
                    out[idx] = matrix[idx];
                }
            }
            continue;
        }

        for (int c = 0; c < cols; c += (int)__riscv_vsetvl_e32m1((size_t)(cols - c))) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(&matrix[base + c], vl);
            __riscv_vse32_v_i32m1(&out[base + c], v, vl);
        }

        for (int edge_c = 0; edge_c <= cols - 1; edge_c += (cols - 1)) {
            int idx = base + edge_c;
            long long v = (long long)matrix[idx];
            unsigned long long kep = (v < 0) ? (unsigned long long)(-v) : (unsigned long long)v;
            int count = __builtin_popcountll(kep);

            if (count == target_bits) {
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = edge_c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += matrix[rr * cols + cc];
                    }
                }
                out[idx] = local_sum;
            }
        }

        const int *prev_row = matrix + (r - 1) * cols;
        const int *curr_row = matrix + r * cols;
        const int *next_row = matrix + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vmid = __riscv_vle32_v_i32m1(curr_row + c, vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vmid, 31, vl);
            vint32m1_t vabs = __riscv_vxor_vv_i32m1(vmid, vsign, vl);
            vabs = __riscv_vsub_vv_i32m1(vabs, vsign, vl);

            vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
            vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            x = __riscv_vsub_vv_u32m1(x, t, vl);

            vuint32m1_t a = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
            vuint32m1_t b = __riscv_vsrl_vx_u32m1(x, 2, vl);
            b = __riscv_vand_vx_u32m1(b, 0x33333333u, vl);
            x = __riscv_vadd_vv_u32m1(a, b, vl);

            t = __riscv_vsrl_vx_u32m1(x, 4, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);

            t = __riscv_vsrl_vx_u32m1(x, 8, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            t = __riscv_vsrl_vx_u32m1(x, 16, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);

            vuint32m1_t vcnt = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);
            vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vcnt, (uint32_t)target_bits, vl);

            vint32m1_t vsum = __riscv_vle32_v_i32m1(prev_row + c - 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(prev_row + c, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(prev_row + c + 1, vl), vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(curr_row + c - 1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmid, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(curr_row + c + 1, vl), vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(next_row + c - 1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(next_row + c, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(next_row + c + 1, vl), vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vmid, vsum, m, vl);
            __riscv_vse32_v_i32m1(out + base + c, vout, vl);

            c += (int)vl;
        }
    }
}
