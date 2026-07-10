/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3222
 * Dataset record id: teacher::codenet_7a489df6ecba080a_variant_b::grounded_direct_v1
 * sample_id: codenet_7a489df6ecba080a_variant_b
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
int tail_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int n) {
    int r, c, rr, cc;
    int sz = 0;
    int start = rows;
    int seen = 0;
    int processed = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || n <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int has_value = 0;
        for (c = 0; c < cols; ++c) {
            if (src[r * cols + c] != 0.0f) {
                has_value = 1;
                break;
            }
        }
        if (has_value) {
            ++sz;
        }
    }

    if (sz == 0) {
        for (r = 0; r < rows * cols; ++r) {
            dst[r] = 0.0f;
        }
        return 0;
    }

    if (n > sz) {
        n = sz;
    }

    for (r = 0; r < rows; ++r) {
        int has_value = 0;
        for (c = 0; c < cols; ++c) {
            if (src[r * cols + c] != 0.0f) {
                has_value = 1;
                break;
            }
        }
        if (!has_value) {
            continue;
        }
        if (seen == sz - n) {
            start = r;
            break;
        }
        ++seen;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    for (r = start; r < rows; ++r) {
        int has_value = 0;
        for (c = 0; c < cols; ++c) {
            if (src[r * cols + c] != 0.0f) {
                has_value = 1;
                break;
            }
        }
        if (!has_value) {
            continue;
        }

        for (c = 0; c < cols; ++c) {
            float sum = 0.0f;
            for (rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                }
            }
            dst[r * cols + c] = sum;
        }
        ++processed;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tail_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int n)
{
    int r, c, rr, cc;
    int sz = 0;
    int start = rows;
    int seen = 0;
    int processed = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || n <= 0) {
        return 0;
    }

    int row_has[rows];
    for (r = 0; r < rows; ++r) {
        int has_value = 0;
        const float *row_ptr = src + r * cols;
        for (c = 0; c < cols; ++c) {
            if (row_ptr[c] != 0.0f) {
                has_value = 1;
                break;
            }
        }
        row_has[r] = has_value;
        if (has_value) {
            ++sz;
        }
    }

    if (sz == 0) {
        int total = rows * cols;
        for (r = 0; r < total; ++r) {
            dst[r] = 0.0f;
        }
        return 0;
    }

    if (n > sz) {
        n = sz;
    }

    for (r = 0; r < rows; ++r) {
        if (!row_has[r]) {
            continue;
        }
        if (seen == sz - n) {
            start = r;
            break;
        }
        ++seen;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + idx, vl);
            __riscv_vse32_v_f32m1(dst + idx, v, vl);
            idx += (int)vl;
        }
    }

    for (r = start; r < rows; ++r) {
        if (!row_has[r]) {
            continue;
        }

        const float *row_m1 = (r > 0) ? (src + (r - 1) * cols) : 0;
        const float *row_0 = src + r * cols;
        const float *row_p1 = (r + 1 < rows) ? (src + (r + 1) * cols) : 0;
        float *dst_row = dst + r * cols;

        if (cols == 1) {
            float sum = 0.0f;
            if (row_m1) {
                sum += row_m1[0];
            }
            sum += row_0[0];
            if (row_p1) {
                sum += row_p1[0];
            }
            dst_row[0] = sum;
            ++processed;
            continue;
        }

        {
            float sum_left = 0.0f;
            if (row_m1) {
                sum_left += row_m1[0] + row_m1[1];
            }
            sum_left += row_0[0] + row_0[1];
            if (row_p1) {
                sum_left += row_p1[0] + row_p1[1];
            }
            dst_row[0] = sum_left;
        }

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vfloat32m1_t acc = __riscv_vle32_v_f32m1(row_0 + c, vl);
            acc = __riscv_vfmul_vf_f32m1(acc, 0.0f, vl);

            if (row_m1) {
                const float *base = row_m1 + c;
                vfloat32m1_t vlft = __riscv_vle32_v_f32m1(base - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(base, vl);
                vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(base + 1, vl);
                vfloat32m1_t vtmp = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                vtmp = __riscv_vfadd_vv_f32m1(vtmp, vrgt, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, vtmp, vl);
            }

            {
                const float *base = row_0 + c;
                vfloat32m1_t vlft = __riscv_vle32_v_f32m1(base - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(base, vl);
                vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(base + 1, vl);
                vfloat32m1_t vtmp = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                vtmp = __riscv_vfadd_vv_f32m1(vtmp, vrgt, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, vtmp, vl);
            }

            if (row_p1) {
                const float *base = row_p1 + c;
                vfloat32m1_t vlft = __riscv_vle32_v_f32m1(base - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(base, vl);
                vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(base + 1, vl);
                vfloat32m1_t vtmp = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                vtmp = __riscv_vfadd_vv_f32m1(vtmp, vrgt, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, vtmp, vl);
            }

            __riscv_vse32_v_f32m1(dst_row + c, acc, vl);
            c += (int)vl;
        }

        {
            int last = cols - 1;
            float sum_right = 0.0f;
            if (row_m1) {
                sum_right += row_m1[last - 1] + row_m1[last];
            }
            sum_right += row_0[last - 1] + row_0[last];
            if (row_p1) {
                sum_right += row_p1[last - 1] + row_p1[last];
            }
            dst_row[last] = sum_right;
        }

        ++processed;
    }

    return processed;
}
