/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5301
 * Dataset record id: teacher::codenet_d2b8f1b436e248ea_variant_b::grounded_direct_v1
 * sample_id: codenet_d2b8f1b436e248ea_variant_b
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
void extract_rowwise_topk_neighbor_sums(const int *matrix, int rows, int cols, int k, int *topk) {
    if (!matrix || !topk || rows <= 0 || cols <= 0 || k <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < k; ++t) {
            topk[r * k + t] = -2147483647;
        }

        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += matrix[base + cc];
                }
            }

            for (int pos = 0; pos < k; ++pos) {
                int out_idx = r * k + pos;
                if (sum > topk[out_idx]) {
                    for (int s = k - 1; s > pos; --s) {
                        topk[r * k + s] = topk[r * k + s - 1];
                    }
                    topk[out_idx] = sum;
                    break;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void extract_rowwise_topk_neighbor_sums(const int *matrix, int rows, int cols, int k, int *topk)
{
    if (!matrix || !topk || rows <= 0 || cols <= 0 || k <= 0) {
        return;
    }

    const int sentinel = -2147483647;

    for (int r = 0; r < rows; ++r) {
        int *topk_row = topk + r * k;
        for (int t = 0; t < k; ++t) {
            topk_row[t] = sentinel;
        }

        const int prefill = (k < cols) ? k : cols;
        for (int c = 0; c < prefill; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    sum += matrix[base + cc];
                }
            }

            for (int pos = 0; pos < k; ++pos) {
                if (sum > topk_row[pos]) {
                    for (int s = k - 1; s > pos; --s) {
                        topk_row[s] = topk_row[s - 1];
                    }
                    topk_row[pos] = sum;
                    break;
                }
            }
        }

        if (prefill == cols) {
            continue;
        }

        int threshold = topk_row[k - 1];
        int c = prefill;

        if (c <= cols - 2) {
            const int r0 = r - 1;
            const int r1 = r;
            const int r2 = r + 1;

            int remaining = (cols - 1) - c;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                if ((unsigned)r0 < (unsigned)rows) {
                    const int *row_ptr = matrix + r0 * cols + c;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                }

                {
                    const int *row_ptr = matrix + r1 * cols + c;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                }

                if ((unsigned)r2 < (unsigned)rows) {
                    const int *row_ptr = matrix + r2 * cols + c;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                }

                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vacc, threshold, vl);
                if (__riscv_vfirst_m_b32(m_gt, vl) >= 0) {
                    size_t n_cand = __riscv_vcpop_m_b32(m_gt, vl);
                    if (n_cand) {
                        vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vacc, m_gt, vl);
                        size_t vl_store = __riscv_vsetvl_e32m1(n_cand);
                        int sums_buf[n_cand];
                        __riscv_vse32_v_i32m1((int32_t *)sums_buf, vpacked, vl_store);

                        for (size_t t = 0; t < n_cand; ++t) {
                            int sum = sums_buf[t];
                            if (sum <= topk_row[k - 1]) {
                                continue;
                            }
                            for (int pos = 0; pos < k; ++pos) {
                                if (sum > topk_row[pos]) {
                                    for (int s = k - 1; s > pos; --s) {
                                        topk_row[s] = topk_row[s - 1];
                                    }
                                    topk_row[pos] = sum;
                                    break;
                                }
                            }
                        }
                        threshold = topk_row[k - 1];
                    }
                }

                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        {
            int c_last = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    sum += matrix[base + cc];
                }
            }

            if (sum > topk_row[k - 1]) {
                for (int pos = 0; pos < k; ++pos) {
                    if (sum > topk_row[pos]) {
                        for (int s = k - 1; s > pos; --s) {
                            topk_row[s] = topk_row[s - 1];
                        }
                        topk_row[pos] = sum;
                        break;
                    }
                }
            }
        }
    }
}
