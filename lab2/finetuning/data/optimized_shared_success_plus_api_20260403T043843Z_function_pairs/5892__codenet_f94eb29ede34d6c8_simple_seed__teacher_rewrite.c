/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5892
 * Dataset record id: teacher::codenet_f94eb29ede34d6c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_f94eb29ede34d6c8_simple_seed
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
int decode(const char *s){
    int a = 1;
    int ans = 0;
    int i;
    for(i = 0; s[i] != '\0'; ++i){
        char ch = s[i];
        if(ch >= '0' && ch <= '9'){
            a = ch - '0';
        }else{
            switch(ch){
                case 'm': ans += a * 1000; a = 1; break;
                case 'c': ans += a * 100; a = 1; break;
                case 'x': ans += a * 10; a = 1; break;
                case 'i': ans += a; a = 1; break;
                default: break;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char *s)
{
    int a = 1;
    int ans = 0;
    const char *p = s;
    int done = 0;

    while (!done) {
        int32_t contrib[256];
        int count = 0;

        for (; count < 256; ++count) {
            char ch = p[count];
            if (ch == '\0') {
                done = 1;
                break;
            }

            if (ch >= '0' && ch <= '9') {
                a = (int)(ch - '0');
                contrib[count] = 0;
            } else {
                int add = 0;
                switch (ch) {
                    case 'm': add = a * 1000; a = 1; break;
                    case 'c': add = a * 100;  a = 1; break;
                    case 'x': add = a * 10;   a = 1; break;
                    case 'i': add = a;        a = 1; break;
                    default: break;
                }
                contrib[count] = (int32_t)add;
            }
        }

        if (count > 0) {
            int offset = 0;
            int remaining = count;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1(contrib + offset, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                offset += (int)vl;
                remaining -= (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            ans += (int)__riscv_vmv_x_s_i32m1_i32(vred);

            p += count;
        }
    }

    return ans;
}
