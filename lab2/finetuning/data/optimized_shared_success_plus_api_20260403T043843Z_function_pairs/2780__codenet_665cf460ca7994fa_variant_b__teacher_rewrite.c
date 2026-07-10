/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2780
 * Dataset record id: teacher::codenet_665cf460ca7994fa_variant_b::grounded_direct_v1
 * sample_id: codenet_665cf460ca7994fa_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void merge_csr_and_neighborhood_sum(
    const int *a_row_ptr,
    const int *a_col_idx,
    const float *a_val,
    const int *b_row_ptr,
    const int *b_col_idx,
    const float *b_val,
    float *out,
    float *neigh,
    int rows,
    int cols)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        int row_base = r * cols;
        while (c < cols) {
            out[row_base + c] = 0.0f;
            c++;
        }

        int pa = a_row_ptr[r];
        int pb = b_row_ptr[r];
        int enda = a_row_ptr[r + 1];
        int endb = b_row_ptr[r + 1];

        while (pa < enda || pb < endb) {
            if (pb >= endb || (pa < enda && a_col_idx[pa] < b_col_idx[pb])) {
                int col = a_col_idx[pa];
                if (col >= 0 && col < cols) {
                    out[row_base + col] += a_val[pa];
                }
                pa++;
            } else if (pa >= enda || b_col_idx[pb] < a_col_idx[pa]) {
                int col = b_col_idx[pb];
                if (col >= 0 && col < cols) {
                    out[row_base + col] += b_val[pb];
                }
                pb++;
            } else {
                int col = a_col_idx[pa];
                if (col >= 0 && col < cols) {
                    out[row_base + col] += a_val[pa] + b_val[pb];
                }
                pa++;
                pb++;
            }
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            float sum = 0.0f;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    int nbase = rr * cols;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += out[nbase + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            neigh[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_csr_and_neighborhood_sum(const int *a_row_ptr, const int *a_col_idx,
                                    const float *a_val, const int *b_row_ptr,
                                    const int *b_col_idx, const float *b_val,
                                    float *out, float *neigh, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(out + row_base + c, vz, vl);
            c += (int)vl;
        }

        int pa = a_row_ptr[r];
        int pb = b_row_ptr[r];
        int enda = a_row_ptr[r + 1];
        int endb = b_row_ptr[r + 1];

        while (pa < enda || pb < endb) {
            if (pb >= endb || (pa < enda && a_col_idx[pa] < b_col_idx[pb])) {
                int col = a_col_idx[pa];
                if ((unsigned)col < (unsigned)cols) {
                    out[row_base + col] += a_val[pa];
                }
                pa++;
            } else if (pa >= enda || b_col_idx[pb] < a_col_idx[pa]) {
                int col = b_col_idx[pb];
                if ((unsigned)col < (unsigned)cols) {
                    out[row_base + col] += b_val[pb];
                }
                pb++;
            } else {
                int col = a_col_idx[pa];
                if ((unsigned)col < (unsigned)cols) {
                    out[row_base + col] += a_val[pa] + b_val[pb];
                }
                pa++;
                pb++;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                float sum = 0.0f;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if ((unsigned)rr < (unsigned)rows) {
                        int nbase = rr * cols;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if ((unsigned)cc < (unsigned)cols) {
                                sum += out[nbase + cc];
                            }
                        }
                    }
                }
                neigh[row_base + c] = sum;
            }
            continue;
        }

        {
            float sum = 0.0f;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    int nbase = rr * cols;
                    for (int cc = -1; cc <= 1; ++cc) {
                        int idx = cc;
                        if ((unsigned)idx < (unsigned)cols) {
                            sum += out[nbase + idx];
                        }
                    }
                }
            }
            neigh[row_base] = sum;
        }

        const float *rowm1 = (r > 0) ? (out + (row_base - cols)) : (const float *)0;
        const float *row0 = out + row_base;
        const float *rowp1 = (r + 1 < rows) ? (out + (row_base + cols)) : (const float *)0;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            if (rowm1) {
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowm1 + c - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(rowm1 + c, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowm1 + c + 1, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vmid, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);
            }

            {
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(row0 + c, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(row0 + c + 1, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vmid, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);
            }

            if (rowp1) {
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowp1 + c - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(rowp1 + c, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowp1 + c + 1, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vmid, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);
            }

            __riscv_vse32_v_f32m1(neigh + row_base + c, vsum, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            float sum = 0.0f;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    int nbase = rr * cols;
                    for (int cc = c_last - 1; cc <= c_last + 1; ++cc) {
                        if ((unsigned)cc < (unsigned)cols) {
                            sum += out[nbase + cc];
                        }
                    }
                }
            }
            neigh[row_base + c_last] = sum;
        }
    }
}
