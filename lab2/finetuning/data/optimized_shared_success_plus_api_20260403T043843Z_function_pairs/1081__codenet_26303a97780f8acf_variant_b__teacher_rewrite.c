/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1081
 * Dataset record id: teacher::codenet_26303a97780f8acf_variant_b::grounded_direct_v1
 * sample_id: codenet_26303a97780f8acf_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long threshold_neighborhood_sum(const int *matrix, int rows, int cols, int threshold) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;
    while (r < rows) {
        int row_base = r * cols;
        int st = 0;
        int fi = cols - 1;

        while (st <= fi) {
            int mid = st + (fi - st) / 2;
            if (matrix[row_base + mid] < threshold) {
                st = mid + 1;
            } else {
                fi = mid - 1;
            }
        }

        int c = st;
        while (c < cols) {
            int acc = matrix[row_base + c];

            if (r > 0) {
                acc += matrix[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                acc += matrix[(r + 1) * cols + c];
            }
            if (c > 0) {
                acc += matrix[row_base + (c - 1)];
            }
            if (c + 1 < cols) {
                acc += matrix[row_base + (c + 1)];
            }

            total += acc;
            c++;
        }

        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long threshold_neighborhood_sum(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;
    while (r < rows) {
        int row_base = r * cols;
        int st = 0;
        int fi = cols - 1;

        while (st <= fi) {
            int mid = st + (fi - st) / 2;
            if (matrix[row_base + mid] < threshold) {
                st = mid + 1;
            } else {
                fi = mid - 1;
            }
        }

        if (st < cols) {
            const int *row_ptr = matrix + row_base;
            const int *up_ptr = (r > 0) ? (matrix + (r - 1) * cols) : (const int *)0;
            const int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * cols) : (const int *)0;

            int c = st;
            int interior_start = st < 1 ? 1 : st;
            int interior_end = cols - 1;

            while (c < interior_start) {
                int acc = row_ptr[c];
                if (up_ptr != 0) {
                    acc += up_ptr[c];
                }
                if (down_ptr != 0) {
                    acc += down_ptr[c];
                }
                if (c > 0) {
                    acc += row_ptr[c - 1];
                }
                if (c + 1 < cols) {
                    acc += row_ptr[c + 1];
                }
                total += (long long)acc;
                c++;
            }

            if (c < interior_end) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
                int step = (int)vlmax;
                int len = interior_end - c;
                int vec_stop = c + (len / step) * step;

                if (vec_stop > c) {
                    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

                    if (up_ptr != 0 && down_ptr != 0) {
                        for (int cc = c; cc < vec_stop; cc += step) {
                            size_t vl = vlmax;
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + cc, vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + cc - 1, vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + cc + 1, vl);
                            vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + cc, vl);
                            vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + cc, vl);

                            vint64m2_t acc64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vleft, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vright, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vup, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vdown, vl), vl);

                            vsum = __riscv_vadd_vv_i64m2(vsum, acc64, vl);
                        }
                    } else if (up_ptr != 0) {
                        for (int cc = c; cc < vec_stop; cc += step) {
                            size_t vl = vlmax;
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + cc, vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + cc - 1, vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + cc + 1, vl);
                            vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + cc, vl);

                            vint64m2_t acc64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vleft, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vright, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vup, vl), vl);

                            vsum = __riscv_vadd_vv_i64m2(vsum, acc64, vl);
                        }
                    } else if (down_ptr != 0) {
                        for (int cc = c; cc < vec_stop; cc += step) {
                            size_t vl = vlmax;
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + cc, vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + cc - 1, vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + cc + 1, vl);
                            vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + cc, vl);

                            vint64m2_t acc64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vleft, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vright, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vdown, vl), vl);

                            vsum = __riscv_vadd_vv_i64m2(vsum, acc64, vl);
                        }
                    } else {
                        for (int cc = c; cc < vec_stop; cc += step) {
                            size_t vl = vlmax;
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + cc, vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + cc - 1, vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + cc + 1, vl);

                            vint64m2_t acc64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vleft, vl), vl);
                            acc64 = __riscv_vadd_vv_i64m2(acc64, __riscv_vsext_vf2_i64m2(vright, vl), vl);

                            vsum = __riscv_vadd_vv_i64m2(vsum, acc64, vl);
                        }
                    }

                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
                    int64_t chunk_sum = 0;
                    __riscv_vse64_v_i64m1(&chunk_sum, vred, 1);
                    total += (long long)chunk_sum;
                }

                for (int cc = vec_stop; cc < interior_end; ++cc) {
                    int acc = row_ptr[cc];
                    if (up_ptr != 0) {
                        acc += up_ptr[cc];
                    }
                    if (down_ptr != 0) {
                        acc += down_ptr[cc];
                    }
                    acc += row_ptr[cc - 1];
                    acc += row_ptr[cc + 1];
                    total += (long long)acc;
                }

                c = interior_end;
            }

            while (c < cols) {
                int acc = row_ptr[c];
                if (up_ptr != 0) {
                    acc += up_ptr[c];
                }
                if (down_ptr != 0) {
                    acc += down_ptr[c];
                }
                if (c > 0) {
                    acc += row_ptr[c - 1];
                }
                if (c + 1 < cols) {
                    acc += row_ptr[c + 1];
                }
                total += (long long)acc;
                c++;
            }
        }

        r++;
    }

    return total;
}
