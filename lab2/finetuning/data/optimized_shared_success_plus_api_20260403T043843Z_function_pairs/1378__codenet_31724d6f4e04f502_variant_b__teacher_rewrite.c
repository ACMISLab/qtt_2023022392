/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1378
 * Dataset record id: teacher::codenet_31724d6f4e04f502_variant_b::grounded_direct_v1
 * sample_id: codenet_31724d6f4e04f502_variant_b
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
int calendar_prefix_neighborhood_sum(const int table[12][31], int month, int day) {
    if (month < 1) month = 1;
    if (month > 12) month = 12;
    if (day < 1) day = 1;
    if (day > 31) day = 31;

    int target_m = month - 1;
    int target_d = day - 1;
    int total = 0;

    for (int m = 0; m <= target_m; ++m) {
        int end_d = (m == target_m) ? target_d : 30;
        for (int d = 0; d <= end_d; ++d) {
            for (int dm = -1; dm <= 1; ++dm) {
                int mm = m + dm;
                if (mm < 0 || mm >= 12) continue;
                for (int dd = -1; dd <= 1; ++dd) {
                    int nn = d + dd;
                    if (nn < 0 || nn >= 31) continue;
                    total += table[mm][nn];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calendar_prefix_neighborhood_sum(const int table[12][31], int month, int day)
{
    if (month < 1) month = 1;
    if (month > 12) month = 12;
    if (day < 1) day = 1;
    if (day > 31) day = 31;

    int target_m = month - 1;
    int target_d = day - 1;
    int scalar_total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int m = 0; m <= target_m; ++m) {
        int end_d = (m == target_m) ? target_d : 30;

        if (end_d >= 0) {
            int d0 = 0;
            for (int dm = -1; dm <= 1; ++dm) {
                int mm = m + dm;
                if (mm < 0 || mm >= 12) continue;
                for (int dd = -1; dd <= 1; ++dd) {
                    int nn = d0 + dd;
                    if (nn < 0 || nn >= 31) continue;
                    scalar_total += table[mm][nn];
                }
            }

            if (end_d != 0) {
                int d1 = end_d;
                for (int dm = -1; dm <= 1; ++dm) {
                    int mm = m + dm;
                    if (mm < 0 || mm >= 12) continue;
                    for (int dd = -1; dd <= 1; ++dd) {
                        int nn = d1 + dd;
                        if (nn < 0 || nn >= 31) continue;
                        scalar_total += table[mm][nn];
                    }
                }
            }
        }

        if (end_d >= 2) {
            int d = 1;
            while (d <= end_d - 1) {
                size_t avl = (size_t)(end_d - d);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int dm = -1; dm <= 1; ++dm) {
                    int mm = m + dm;
                    if (mm < 0 || mm >= 12) continue;

                    const int32_t *row = (const int32_t *)&table[mm][0];

                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (d - 1), vl);
                    vint32m1_t vmid  = __riscv_vle32_v_i32m1(row + d, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row + (d + 1), vl);

                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                }

                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);

                d += (int)vl;
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t vec_total = 0;
    __riscv_vse32_v_i32m1(&vec_total, vred, 1);
    return scalar_total + (int)vec_total;
}
