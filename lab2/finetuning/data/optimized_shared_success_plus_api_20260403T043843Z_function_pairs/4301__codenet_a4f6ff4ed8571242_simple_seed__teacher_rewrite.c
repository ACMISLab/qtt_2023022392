/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4301
 * Dataset record id: teacher::codenet_a4f6ff4ed8571242_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4f6ff4ed8571242_simple_seed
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
int simple_seed_eval(const char *s, int n, const int *mp) {
    int i = 0;
    int res = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') {
            int d = (int)(c - '0');
            i++;
            if (i < n) {
                res += d * mp[(unsigned char)s[i]];
            }
        } else {
            res += mp[c];
        }
        i++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_eval(const char *s, int n, const int *mp)
{
    int i = 0;
    int res = 0;
    const int32_t *mp32 = (const int32_t *)mp;

    while (i < n) {
        int32_t contrib[256];
        int k = 0;

        while (i < n && k < (int)(sizeof(contrib) / sizeof(contrib[0]))) {
            unsigned char c = (unsigned char)s[i];
            if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
                int d = (int)(c - (unsigned char)'0');
                i++;
                if (i < n) {
                    unsigned char c2 = (unsigned char)s[i];
                    contrib[k++] = (int32_t)(d * mp32[c2]);
                }
            } else {
                contrib[k++] = mp32[c];
            }
            i++;
        }

        if (k > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int j = 0; j < k;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(k - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(contrib + j, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                j += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            int32_t part = 0;
            __riscv_vse32_v_i32m1(&part, red, (size_t)1);
            res += (int)part;
        }
    }

    return res;
}
