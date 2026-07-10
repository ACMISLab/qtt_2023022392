/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5874
 * Dataset record id: teacher::codenet_f76dd3f0b8c4fd62_simple_seed::grounded_direct_v1
 * sample_id: codenet_f76dd3f0b8c4fd62_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int get_days(int Y, int M, int D, const int *month_days){
    int sum = 0;
    int years = Y - 1;
    sum += years * 195;
    sum += (years / 3) * 5;
    for (int j = 0; j < M - 1; ++j){
        sum += *(month_days + j);
    }
    sum += D;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_days(int Y, int M, int D, const int *month_days)
{
    int years = Y - 1;
    int sum = years * 195;
    sum += (years / 3) * 5;

    int n = M - 1;
    if (n > 0) {
        const int32_t *md = (const int32_t *)month_days;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        const int step = (int)vlmax;
        for (; j + step <= n; j += step) {
            vint32m1_t vmd = __riscv_vle32_v_i32m1(md + j, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmd, vlmax);
        }

        int rem = n - j;
        if (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vmd = __riscv_vle32_v_i32m1(md + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmd, vl);
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, vred, (size_t)1);
        sum += (int)partial;
    }

    sum += D;
    return sum;
}
