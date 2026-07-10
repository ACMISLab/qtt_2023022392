/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4239
 * Dataset record id: teacher::codenet_a2dfa8eaf8081810_variant_b::grounded_direct_v1
 * sample_id: codenet_a2dfa8eaf8081810_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void fold_merge_neighborhood(const float *x, float *y, float *temp, int rows, int cols, int left, int mid, int right) {
    int r, k;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (left < 0) left = 0;
    if (right >= cols) right = cols - 1;

    if (left >= right) {
        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            for (k = 0; k < cols; ++k) {
                y[base + k] = x[base + k];
            }
        }
        return;
    }

    if (mid < left) mid = left;
    if (mid >= right) mid = right - 1;

    for (r = 0; r < rows; ++r) {
        int base = r * cols;
        int i, j;

        for (i = left; i <= mid; ++i) {
            temp[base + i] = x[base + i];
        }
        for (i = mid + 1, j = right; i <= right; ++i, --j) {
            temp[base + i] = x[base + j];
        }

        i = left;
        j = right;
        for (k = left; k <= right; ++k) {
            float pivot;
            float sum;
            int r0, r1, c0, c1;
            int rr, cc, count = 0;

            if (i <= mid && (j < mid + 1 || temp[base + i] <= temp[base + j])) {
                pivot = temp[base + i];
                ++i;
            } else {
                pivot = temp[base + j];
                --j;
            }

            r0 = (r > 0) ? (r - 1) : r;
            r1 = (r + 1 < rows) ? (r + 1) : r;
            c0 = (k > left) ? (k - 1) : k;
            c1 = (k < right) ? (k + 1) : k;

            sum = pivot;
            for (rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (cc = c0; cc <= c1; ++cc) {
                    sum += x[row_base + cc];
                    ++count;
                }
            }

            y[base + k] = sum / (float)(count + 1);
        }

        for (k = 0; k < left; ++k) {
            y[base + k] = x[base + k];
        }
        for (k = right + 1; k < cols; ++k) {
            y[base + k] = x[base + k];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fold_merge_neighborhood(const float *x, float *y, float *temp, int rows, int cols, int left, int mid, int right)
{
    int r, k;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (left < 0) left = 0;
    if (right >= cols) right = cols - 1;

    if (left >= right) {
        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            int p = 0;
            while (p < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - p));
                vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + base + p, vl);
                __riscv_vse32_v_f32m1(y + base + p, vx, vl);
                p += (int)vl;
            }
        }
        return;
    }

    if (mid < left) mid = left;
    if (mid >= right) mid = right - 1;

    for (r = 0; r < rows; ++r) {
        int base = r * cols;
        int i, j;

        i = left;
        while (i <= mid) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mid - i + 1));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + base + i, vl);
            __riscv_vse32_v_f32m1(temp + base + i, vx, vl);
            i += (int)vl;
        }

        for (i = mid + 1, j = right; i <= right; ++i, --j) {
            temp[base + i] = x[base + j];
        }

        i = left;
        j = right;
        for (k = left; k <= right; ++k) {
            float pivot;
            if (i <= mid && (j < mid + 1 || temp[base + i] <= temp[base + j])) {
                pivot = temp[base + i];
                ++i;
            } else {
                pivot = temp[base + j];
                --j;
            }
            y[base + k] = pivot;
        }

        {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int row_span = r1 - r0 + 1;

            if (left == right) {
                float sum = y[base + left];
                int count = 0;
                int c0 = left, c1 = left;
                int rr, cc;
                for (rr = r0; rr <= r1; ++rr) {
                    int row_base = rr * cols;
                    for (cc = c0; cc <= c1; ++cc) {
                        sum += x[row_base + cc];
                        ++count;
                    }
                }
                y[base + left] = sum / (float)(count + 1);
            } else {
                int edge_k[2];
                edge_k[0] = left;
                edge_k[1] = right;

                for (int e = 0; e < 2; ++e) {
                    int kk = edge_k[e];
                    float sum = y[base + kk];
                    int count = 0;
                    int c0 = (kk > left) ? (kk - 1) : kk;
                    int c1 = (kk < right) ? (kk + 1) : kk;
                    int rr, cc;
                    for (rr = r0; rr <= r1; ++rr) {
                        int row_base = rr * cols;
                        for (cc = c0; cc <= c1; ++cc) {
                            sum += x[row_base + cc];
                            ++count;
                        }
                    }
                    y[base + kk] = sum / (float)(count + 1);
                }

                if (right - left >= 2) {
                    int ks = left + 1;
                    int ke = right - 1;
                    float denom = (float)(row_span * 3 + 1);
                    int p = ks;

                    while (p <= ke) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(ke - p + 1));
                        vfloat32m1_t sumv = __riscv_vle32_v_f32m1(y + base + p, vl);

                        for (int rr = r0; rr <= r1; ++rr) {
                            int row_base = rr * cols + p;
                            vfloat32m1_t vlft = __riscv_vle32_v_f32m1(x + row_base - 1, vl);
                            vfloat32m1_t vmid = __riscv_vle32_v_f32m1(x + row_base, vl);
                            vfloat32m1_t vrgt = __riscv_vle32_v_f32m1(x + row_base + 1, vl);
                            vfloat32m1_t t = __riscv_vfadd_vv_f32m1(vlft, vmid, vl);
                            t = __riscv_vfadd_vv_f32m1(t, vrgt, vl);
                            sumv = __riscv_vfadd_vv_f32m1(sumv, t, vl);
                        }

                        sumv = __riscv_vfdiv_vf_f32m1(sumv, denom, vl);
                        __riscv_vse32_v_f32m1(y + base + p, sumv, vl);
                        p += (int)vl;
                    }
                }
            }
        }

        k = 0;
        while (k < left) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(left - k));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + base + k, vl);
            __riscv_vse32_v_f32m1(y + base + k, vx, vl);
            k += (int)vl;
        }

        k = right + 1;
        while (k < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + base + k, vl);
            __riscv_vse32_v_f32m1(y + base + k, vx, vl);
            k += (int)vl;
        }
    }
}
