/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3738
 * Dataset record id: teacher::codenet_8fef0401d89a7c5b_variant_b::grounded_direct_v1
 * sample_id: codenet_8fef0401d89a7c5b_variant_b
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
int normalize_gcd_blocks(int *matrix, int rows, int cols, int stride, int block_rows, int block_cols) {
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    int changed = 0;
    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            long long g = 0;
            int r = br;
            while (r < r_end) {
                int base = r * stride;
                int c = bc;
                while (c < c_end) {
                    long long v = matrix[base + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            long long x = g;
                            long long y = v;
                            while (y != 0) {
                                long long rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g > 1) {
                r = br;
                while (r < r_end) {
                    int base = r * stride;
                    int c = bc;
                    while (c < c_end) {
                        int idx = base + c;
                        int old = matrix[idx];
                        if (old != 0) {
                            int now = (int)(old / g);
                            if (now != old) {
                                matrix[idx] = now;
                                changed++;
                            }
                        }
                        c++;
                    }
                    r++;
                }
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_gcd_blocks(int *matrix, int rows, int cols, int stride, int block_rows, int block_cols)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = rows;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vchanged = __riscv_vmv_v_x_i32m1(0, vlmax);

    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            long long g = 0;
            int r = br;
            while (r < r_end) {
                int base = r * stride;
                int c = bc;
                while (c < c_end) {
                    long long v = matrix[base + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            long long x = g;
                            long long y = v;
                            while (y != 0) {
                                long long rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g > 1) {
                r = br;
                while (r < r_end) {
                    int base = r * stride;
                    int count = c_end - bc;
                    int i = 0;
                    if (g <= 2147483647LL) {
                        const int div = (int)g;
                        while (i < count) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                            int *ptr = matrix + base + bc + i;
                            vint32m1_t old = __riscv_vle32_v_i32m1(ptr, vl);
                            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(old, 0, vl);

                            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                            vint32m1_t inc = __riscv_vmerge_vvm_i32m1(zeros, ones, m_nz, vl);
                            vchanged = __riscv_vadd_vv_i32m1(vchanged, inc, vl);

                            vint32m1_t now = __riscv_vdiv_vx_i32m1(old, div, vl);
                            __riscv_vse32_v_i32m1(ptr, now, vl);
                            i += (int)vl;
                        }
                    } else {
                        while (i < count) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                            int *ptr = matrix + base + bc + i;
                            vint32m1_t old = __riscv_vle32_v_i32m1(ptr, vl);
                            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(old, 0, vl);

                            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                            vint32m1_t inc = __riscv_vmerge_vvm_i32m1(zeros, ones, m_nz, vl);
                            vchanged = __riscv_vadd_vv_i32m1(vchanged, inc, vl);

                            vint32m1_t minus1 = __riscv_vmv_v_x_i32m1(-1, vl);
                            vint32m1_t out = __riscv_vmerge_vvm_i32m1(zeros, minus1, m_nz, vl);
                            __riscv_vse32_v_i32m1(ptr, out, vl);
                            i += (int)vl;
                        }
                    }
                    r++;
                }
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
