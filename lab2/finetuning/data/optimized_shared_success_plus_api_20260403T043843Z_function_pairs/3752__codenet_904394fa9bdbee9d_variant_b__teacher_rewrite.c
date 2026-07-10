/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3752
 * Dataset record id: teacher::codenet_904394fa9bdbee9d_variant_b::grounded_direct_v1
 * sample_id: codenet_904394fa9bdbee9d_variant_b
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
int block_rounding_relax(int rows, int cols, int rounds, int quantum, int *matrix) {
    if (rows <= 0 || cols <= 0 || rounds <= 0 || matrix == 0) {
        return 0;
    }
    if (quantum <= 0) {
        quantum = 1;
    }

    int pass = 0;
    while (pass < rounds) {
        int br = 0;
        while (br < rows) {
            int bc = 0;
            while (bc < cols) {
                int r_end = br + 2;
                int c_end = bc + 2;
                if (r_end > rows) {
                    r_end = rows;
                }
                if (c_end > cols) {
                    c_end = cols;
                }

                long long block_sum = 0;
                int block_cnt = 0;
                int r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        block_sum += matrix[r * cols + c];
                        block_cnt++;
                        c++;
                    }
                    r++;
                }

                int avg = (int)(block_sum / block_cnt);

                r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        int idx = r * cols + c;
                        int v = matrix[idx] + avg;
                        v = (v * 105) / 100;

                        int rem = v % quantum;
                        if (rem < 0) {
                            rem += quantum;
                        }
                        if (rem != 0) {
                            v += quantum - rem;
                        }

                        matrix[idx] = v;
                        c++;
                    }
                    r++;
                }

                bc += 2;
            }
            br += 2;
        }
        pass++;
    }

    long long checksum = 0;
    int i = 0;
    int total = rows * cols;
    while (i < total) {
        checksum += matrix[i];
        i++;
    }

    if (checksum < 0) {
        checksum = -checksum;
    }
    return (int)(checksum % 2147483647LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_rounding_relax(int rows, int cols, int rounds, int quantum, int *matrix)
{
    if (rows <= 0 || cols <= 0 || rounds <= 0 || matrix == 0) {
        return 0;
    }
    if (quantum <= 0) {
        quantum = 1;
    }

    int pass = 0;
    while (pass < rounds) {
        int br = 0;
        while (br < rows) {
            int bc = 0;
            while (bc < cols) {
                int r_end = br + 2;
                int c_end = bc + 2;
                if (r_end > rows) {
                    r_end = rows;
                }
                if (c_end > cols) {
                    c_end = cols;
                }

                long long block_sum = 0;
                int block_cnt = 0;
                int r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        block_sum += matrix[r * cols + c];
                        block_cnt++;
                        c++;
                    }
                    r++;
                }

                int avg = (int)(block_sum / block_cnt);

                r = br;
                while (r < r_end) {
                    int base = r * cols + bc;
                    int remaining = c_end - bc;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    int *dst = matrix + base;

                    vint32m1_t v = __riscv_vle32_v_i32m1(dst, vl);
                    v = __riscv_vadd_vx_i32m1(v, avg, vl);
                    v = __riscv_vmul_vx_i32m1(v, 105, vl);
                    v = __riscv_vdiv_vx_i32m1(v, 100, vl);

                    vint32m1_t rem = __riscv_vrem_vx_i32m1(v, quantum, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(rem, 0, vl);
                    rem = __riscv_vadd_vx_i32m1_m(mneg, rem, quantum, vl);

                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(rem, 0, vl);
                    vint32m1_t delta = __riscv_vrsub_vx_i32m1(rem, quantum, vl);
                    v = __riscv_vadd_vv_i32m1_m(mnz, v, delta, vl);

                    __riscv_vse32_v_i32m1(dst, v, vl);
                    r++;
                }

                bc += 2;
            }
            br += 2;
        }
        pass++;
    }

    long long checksum = 0;
    int total = rows * cols;
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int i = 0;
        int vec_end = total - (total % (int)vl);
        while (i < vec_end) {
            vint32m1_t v = __riscv_vle32_v_i32m1(matrix + i, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            i += (int)vl;
        }

        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t s = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vl);
        long partial[1];
        __riscv_vse64_v_i64m1(partial, s, 1);
        checksum = (long long)partial[0];

        while (i < total) {
            checksum += matrix[i];
            i++;
        }
    }

    if (checksum < 0) {
        checksum = -checksum;
    }
    return (int)(checksum % 2147483647LL);
}
