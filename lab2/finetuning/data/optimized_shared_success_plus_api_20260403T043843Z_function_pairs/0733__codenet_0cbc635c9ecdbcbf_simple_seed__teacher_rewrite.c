/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0733
 * Dataset record id: teacher::codenet_0cbc635c9ecdbcbf_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cbc635c9ecdbcbf_simple_seed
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
void format_mcxi(int num, char *str) {
    int idx = 0, check = 0, div = 1000;
    const char *mcxi = "mcxi";

    while (check != 4) {
        int q = num / div;
        if (q != 0) {
            if (q != 1) {
                str[idx++] = (char)(q + '0');
            }
            str[idx++] = mcxi[check];
        }
        num %= div;
        div /= 10;
        check++;
    }
    str[idx] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void format_mcxi(int num, char *str)
{
    int32_t q_arr[4];
    int32_t digit_arr[4];

    int div = 1000;
    int tmp = num;
    for (int check = 0; check < 4; ++check) {
        q_arr[check] = (int32_t)(tmp / div);
        tmp %= div;
        div /= 10;
    }

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vq = __riscv_vle32_v_i32m1(q_arr, vl);
    vint32m1_t vdig = __riscv_vadd_vx_i32m1(vq, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1(digit_arr, vdig, vl);

    const char mcxi[4] = { 'm', 'c', 'x', 'i' };
    int idx = 0;
    for (int check = 0; check < 4; ++check) {
        int32_t q = q_arr[check];
        if (q != 0) {
            if (q != 1) {
                str[idx++] = (char)digit_arr[check];
            }
            str[idx++] = mcxi[check];
        }
    }
    str[idx] = '\0';
}
