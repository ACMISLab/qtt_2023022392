/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4254
 * Dataset record id: teacher::codenet_a3682faaa7750b81_simple_seed::grounded_direct_v1
 * sample_id: codenet_a3682faaa7750b81_simple_seed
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
int solve(int y,int m,int d,const int *month_days){
    int today=1;
    for(int i=1;i<y;i++){
        if(i%3) today+=195;
        else today+=200;
    }
    for(int i=1;i<m;i++){
        if(i%2||!(y%3)) today+=month_days[i-1];
        else today+=month_days[i-1]-1;
    }
    return today+d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

int solve(int y, int m, int d, const int *month_days)
{
    int today = 1;

    if (y > 1) {
        int n_years = y - 1;
        int count3 = n_years / 3;
        today += 195 * n_years + 5 * count3;
    }

    if (m > 1) {
        int n_month = m - 1;
        const int32_t *md = (const int32_t *)month_days;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int idx = 0;
        int rem = n_month;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t v = __riscv_vle32_v_i32m1(md + idx, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            idx += (int)vl;
            rem -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int month_sum = (int)__riscv_vmv_x_s_i32m1_i32(red);

        if ((y % 3) != 0) {
            month_sum -= (n_month / 2);
        }

        today += month_sum;
    }

    return today + d;
}
