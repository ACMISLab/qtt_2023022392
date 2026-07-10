/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0466
 * Dataset record id: teacher::codenet_0bff3dfaad1ab611_variant_b::grounded_direct_v1
 * sample_id: codenet_0bff3dfaad1ab611_variant_b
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
int partition_rows_and_neighborhood_energy(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    int r = 0;
    int energy = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            output[r][c] = input[r][c];
            c++;
        }

        {
            int pivot_col = cols / 2;
            int pivot = output[r][pivot_col];
            int i = 0;
            int j = cols - 1;

            while (1) {
                while (i < cols && output[r][i] < pivot) {
                    i++;
                }
                while (j >= 0 && output[r][j] > pivot) {
                    j--;
                }
                if (i >= j) {
                    break;
                }

                {
                    int tmp = output[r][i];
                    output[r][i] = output[r][j];
                    output[r][j] = tmp;
                }
                i++;
                j--;
            }
        }

        r++;
    }

    r = 1;
    while (r + 1 < rows) {
        int c = 1;
        while (c + 1 < cols) {
            int cross = output[r - 1][c] + output[r + 1][c] + output[r][c - 1] + output[r][c + 1];
            int delta = output[r][c] * 4 - cross;
            energy += (delta >= 0) ? delta : -delta;
            c++;
        }
        r++;
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_and_neighborhood_energy(int rows, int cols, const int input[rows][cols],
                                          int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(&input[r][c], vl);
            __riscv_vse32_v_i32m1(&output[r][c], v, vl);
            c += (int)vl;
        }

        int pivot_col = cols / 2;
        int pivot = output[r][pivot_col];
        int i = 0;
        int j = cols - 1;

        while (1) {
            while (i < cols && output[r][i] < pivot) {
                i++;
            }
            while (j >= 0 && output[r][j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }

            int tmp = output[r][i];
            output[r][i] = output[r][j];
            output[r][j] = tmp;
            i++;
            j--;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int r = 1; r + 1 < rows; ++r) {
        const int *up = output[r - 1];
        const int *mid = output[r];
        const int *down = output[r + 1];

        int c = 1;
        const int end = cols - 1;
        while (c < end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            vint32m1_t vup = __riscv_vle32_v_i32m1(up + c, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(mid + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(mid + c + 1, vl);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(mid + c, vl);

            vint32m1_t cross = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            cross = __riscv_vadd_vv_i32m1(cross, vleft, vl);
            cross = __riscv_vadd_vv_i32m1(cross, vright, vl);

            vint32m1_t center4 = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
            vint32m1_t delta = __riscv_vsub_vv_i32m1(center4, cross, vl);

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m_neg = __riscv_vmslt_vv_i32m1_b32(delta, vzero32, vl);
            vint32m1_t neg = __riscv_vsub_vv_i32m1(vzero32, delta, vl);
            vint32m1_t absd = __riscv_vmerge_vvm_i32m1(delta, neg, m_neg, vl);

            vint64m2_t abs64 = __riscv_vsext_vf2_i64m2(absd, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, abs64, vl);

            c += (int)vl;
        }
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax64);
    int64_t energy64 = 0;
    __riscv_vse64_v_i64m1(&energy64, vred, vl1);

    return (int)energy64;
}
