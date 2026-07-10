/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3119
 * Dataset record id: teacher::codenet_75a258653fdbd6e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_75a258653fdbd6e3_simple_seed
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
int math(char wo, int n, const char ch[4], const int num[4]) {
    int ans = 0;
    for (int i = 0; i < 4; ++i) {
        if (wo == ch[i]) {
            ans += num[i] * n;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int math(char wo, int n, const char ch[4], const int num[4])
{
    int32_t filtered[4];
    filtered[0] = (wo == ch[0]) ? (int32_t)num[0] : 0;
    filtered[1] = (wo == ch[1]) ? (int32_t)num[1] : 0;
    filtered[2] = (wo == ch[2]) ? (int32_t)num[2] : 0;
    filtered[3] = (wo == ch[3]) ? (int32_t)num[3] : 0;

    const size_t vl = (size_t)4;
    vint32m1_t v = __riscv_vle32_v_i32m1(filtered, vl);
    v = __riscv_vmul_vx_i32m1(v, (int32_t)n, vl);

    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);

    int32_t out[4];
    __riscv_vse32_v_i32m1(out, red, vl);
    return (int)out[0];
}
