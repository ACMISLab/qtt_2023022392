/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5557
 * Dataset record id: teacher::codenet_ddc3626bb22eac45_simple_seed::grounded_direct_v1
 * sample_id: codenet_ddc3626bb22eac45_simple_seed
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
int enco(int n, const int y[4], const char x[4], char *ret) {
    int pos = 0;
    for (int i = 0; i < 4; ++i) {
        int t = n / y[i];
        n %= y[i];
        if (t > 0) {
            if (t > 1) {
                ret[pos++] = (char)('0' + t);
            }
            ret[pos++] = x[i];
        }
    }
    ret[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enco(int n, const int y[4], const char x[4], char *ret)
{
    int t0 = n / y[0]; n %= y[0];
    int t1 = n / y[1]; n %= y[1];
    int t2 = n / y[2]; n %= y[2];
    int t3 = n / y[3]; n %= y[3];

    int32_t t_arr[4];
    int32_t dig_arr[4];
    int32_t len_arr[4];

    t_arr[0] = (int32_t)t0;
    t_arr[1] = (int32_t)t1;
    t_arr[2] = (int32_t)t2;
    t_arr[3] = (int32_t)t3;

    len_arr[0] = (t0 > 0) + (t0 > 1);
    len_arr[1] = (t1 > 0) + (t1 > 1);
    len_arr[2] = (t2 > 0) + (t2 > 1);
    len_arr[3] = (t3 > 0) + (t3 > 1);

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)t_arr, vl);
    vint32m1_t vdig = __riscv_vadd_vx_i32m1(vt, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1((int32_t *)dig_arr, vdig, vl);

    vint32m1_t vlen = __riscv_vle32_v_i32m1((const int32_t *)len_arr, vl);
    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vlen, vacc0, vl);
    int pos = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    char *p = ret;

    if (t0 > 0) {
        if (t0 > 1) *p++ = (char)dig_arr[0];
        *p++ = x[0];
    }
    if (t1 > 0) {
        if (t1 > 1) *p++ = (char)dig_arr[1];
        *p++ = x[1];
    }
    if (t2 > 0) {
        if (t2 > 1) *p++ = (char)dig_arr[2];
        *p++ = x[2];
    }
    if (t3 > 0) {
        if (t3 > 1) *p++ = (char)dig_arr[3];
        *p++ = x[3];
    }

    ret[pos] = '\0';
    return pos;
}
