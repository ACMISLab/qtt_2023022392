/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0828
 * Dataset record id: teacher::codenet_12e697941200c0b9_variant_b::grounded_direct_v1
 * sample_id: codenet_12e697941200c0b9_variant_b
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
void prime_gated_neighborhood_sum(const int *input, int rows, int cols, int in_stride,
                                  int *composite, int *output, int out_stride) {
    if (!input || !composite || !output || rows <= 0 || cols <= 0) {
        return;
    }
    if (in_stride < cols || out_stride < cols) {
        return;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483646LL) {
        return;
    }
    int total = (int)total_ll;

    for (int i = 0; i <= total; ++i) {
        composite[i] = 0;
    }
    composite[0] = 1;
    if (total >= 1) {
        composite[1] = 1;
    }

    int m = 1;
    while ((long long)(m + 1) * (long long)(m + 1) <= (long long)total) {
        ++m;
    }

    for (int i = 2; i <= m; ++i) {
        if (composite[i] == 0) {
            for (int j = i * i; j <= total; j += i) {
                composite[j] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = output + r * out_stride;
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c + 1;
            int sum = 0;
            int cnt = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *in_row = input + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += in_row[cc];
                    ++cnt;
                }
            }

            if (composite[idx] == 0) {
                out_row[c] = sum;
            } else {
                out_row[c] = (cnt > 0) ? (sum / cnt) : 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_gated_neighborhood_sum(const int *input, int rows, int cols, int in_stride, int *composite, int *output, int out_stride)
{
    if (!input || !composite || !output || rows <= 0 || cols <= 0) {
        return;
    }
    if (in_stride < cols || out_stride < cols) {
        return;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483646LL) {
        return;
    }
    int total = (int)total_ll;

    {
        int i = 0;
        int count = total + 1;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(composite + i), v0, vl);
            i += (int)vl;
        }
    }
    composite[0] = 1;
    if (total >= 1) {
        composite[1] = 1;
    }

    int m = 1;
    while ((long long)(m + 1) * (long long)(m + 1) <= (long long)total) {
        ++m;
    }

    for (int i = 2; i <= m; ++i) {
        if (composite[i] == 0) {
            for (int j = i * i; j <= total; j += i) {
                composite[j] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = output + r * out_stride;
        const int *row_up = (r > 0) ? (input + (r - 1) * in_stride) : 0;
        const int *row_mid = input + r * in_stride;
        const int *row_dn = (r + 1 < rows) ? (input + (r + 1) * in_stride) : 0;
        int valid_rows = (row_up != 0) + 1 + (row_dn != 0);
        int cnt_mid = valid_rows * 3;

        {
            int c = 0;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *in_row = input + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += in_row[cc];
                    ++cnt;
                }
            }
            int idx = r * cols + c + 1;
            if (composite[idx] == 0) {
                out_row[c] = sum;
            } else {
                out_row[c] = (cnt > 0) ? (sum / cnt) : 0;
            }
        }

        if (cols > 2) {
            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_up) {
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_up + c - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_up + c, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_up + c + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                {
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_mid + c, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                if (row_dn) {
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_dn + c, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_dn + c + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                int idx_base = r * cols + c + 1;
                vint32m1_t v_comp = __riscv_vle32_v_i32m1((const int32_t *)(composite + idx_base), vl);
                vbool32_t is_prime = __riscv_vmseq_vx_i32m1_b32(v_comp, 0, vl);
                vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, cnt_mid, vl);
                vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_avg, v_sum, is_prime, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), v_out, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *in_row = input + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += in_row[cc];
                    ++cnt;
                }
            }
            int idx = r * cols + c + 1;
            if (composite[idx] == 0) {
                out_row[c] = sum;
            } else {
                out_row[c] = (cnt > 0) ? (sum / cnt) : 0;
            }
        }
    }
}
