/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4803
 * Dataset record id: teacher::codenet_bb45190df4680fb3_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb45190df4680fb3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void process_row_window(int *restrict row, int now, int *restrict left, int *restrict ret) {
    int l = *left;
    if (now - l < 3) {
        l = now;
    } else {
        while (l < now) {
            *ret += row[l];
            row[l] = 0;
            ++l;
        }
    }
    *left = l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void process_row_window(int *restrict row, int now, int *restrict left, int *restrict ret)
{
    int l = *left;
    int diff = now - l;
    if (diff < 3) {
        *left = now;
        return;
    }

    int *ptr = row + l;
    int remaining = diff;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)ptr, vz, vl);
        ptr += (int)vl;
        remaining -= (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(red);

    *ret += sum;
    *left = now;
}
