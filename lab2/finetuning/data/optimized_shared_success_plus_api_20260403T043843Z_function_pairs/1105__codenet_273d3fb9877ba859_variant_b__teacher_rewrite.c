/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1105
 * Dataset record id: teacher::codenet_273d3fb9877ba859_variant_b::grounded_direct_v1
 * sample_id: codenet_273d3fb9877ba859_variant_b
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
void stride_prune_neighbor_sum(const int *input, int *output, int rows, int cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = input[r * cols + c];
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step < limit; ++step) {
        int pivot = step * cols + step;
        if (output[pivot] != 0) {
            for (int r = step * 2; r < rows; r += step) {
                int idx = r * cols + step;
                int sum = input[idx];
                if (r > 0) {
                    sum += input[(r - 1) * cols + step];
                }
                if (r + 1 < rows) {
                    sum += input[(r + 1) * cols + step];
                }
                output[idx] = sum;
            }

            for (int c = step * 2; c < cols; c += step) {
                int idx = step * cols + c;
                int sum = input[idx];
                if (c > 0) {
                    sum += input[step * cols + (c - 1)];
                }
                if (c + 1 < cols) {
                    sum += input[step * cols + (c + 1)];
                }
                output[idx] = sum;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stride_prune_neighbor_sum(const int *input, int *output, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(input + base + c, vl);
            __riscv_vse32_v_i32m1(output + base + c, v, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step < limit; ++step) {
        int pivot = step * cols + step;
        if (output[pivot] != 0) {
            {
                int start_r = step * 2;
                int max_r_with_down = rows - 2;
                if (start_r <= max_r_with_down) {
                    int n = (max_r_with_down - start_r) / step + 1;
                    const ptrdiff_t stride_elems = (ptrdiff_t)step * (ptrdiff_t)cols;
                    const ptrdiff_t stride_bytes = stride_elems * (ptrdiff_t)sizeof(int);

                    const int32_t *base0 = (const int32_t *)input + (ptrdiff_t)start_r * (ptrdiff_t)cols + step;
                    const int32_t *base_up = base0 - (ptrdiff_t)cols;
                    const int32_t *base_dn = base0 + (ptrdiff_t)cols;
                    int32_t *out_base = (int32_t *)output + (ptrdiff_t)start_r * (ptrdiff_t)cols + step;

                    int t = 0;
                    while (t < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t));
                        const int32_t *p0 = base0 + (ptrdiff_t)t * stride_elems;
                        const int32_t *pup = base_up + (ptrdiff_t)t * stride_elems;
                        const int32_t *pdn = base_dn + (ptrdiff_t)t * stride_elems;

                        vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, stride_bytes, vl);
                        vint32m1_t vup = __riscv_vlse32_v_i32m1(pup, stride_bytes, vl);
                        vint32m1_t vdn = __riscv_vlse32_v_i32m1(pdn, stride_bytes, vl);

                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, vup, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);

                        int32_t *po = out_base + (ptrdiff_t)t * stride_elems;
                        __riscv_vsse32_v_i32m1(po, stride_bytes, vsum, vl);
                        t += (int)vl;
                    }
                }

                int last_r = rows - 1;
                if (start_r <= last_r && ((last_r - start_r) % step) == 0) {
                    int idx = last_r * cols + step;
                    int sum = input[idx];
                    sum += input[(last_r - 1) * cols + step];
                    output[idx] = sum;
                }
            }

            {
                int start_c = step * 2;
                int max_c_with_right = cols - 2;
                if (start_c <= max_c_with_right) {
                    int n = (max_c_with_right - start_c) / step + 1;
                    const ptrdiff_t stride_elems = (ptrdiff_t)step;
                    const ptrdiff_t stride_bytes = stride_elems * (ptrdiff_t)sizeof(int);

                    const int32_t *row0 = (const int32_t *)input + (ptrdiff_t)step * (ptrdiff_t)cols + start_c;
                    const int32_t *row_l = row0 - 1;
                    const int32_t *row_r = row0 + 1;
                    int32_t *out_row = (int32_t *)output + (ptrdiff_t)step * (ptrdiff_t)cols + start_c;

                    int t = 0;
                    while (t < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t));
                        const int32_t *p0 = row0 + (ptrdiff_t)t * stride_elems;
                        const int32_t *pl = row_l + (ptrdiff_t)t * stride_elems;
                        const int32_t *pr = row_r + (ptrdiff_t)t * stride_elems;

                        vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, stride_bytes, vl);
                        vint32m1_t vlv = __riscv_vlse32_v_i32m1(pl, stride_bytes, vl);
                        vint32m1_t vrv = __riscv_vlse32_v_i32m1(pr, stride_bytes, vl);

                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, vlv, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vrv, vl);

                        int32_t *po = out_row + (ptrdiff_t)t * stride_elems;
                        __riscv_vsse32_v_i32m1(po, stride_bytes, vsum, vl);
                        t += (int)vl;
                    }
                }

                int last_c = cols - 1;
                if (start_c <= last_c && ((last_c - start_c) % step) == 0) {
                    int idx = step * cols + last_c;
                    int sum = input[idx];
                    sum += input[step * cols + (last_c - 1)];
                    output[idx] = sum;
                }
            }
        }
    }
}
