/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0027
 * Dataset record id: seed_029_codenet_snippet_84f8271054697b1a
 * sample_id: seed_029_codenet_snippet_84f8271054697b1a
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
long long seed_fn_029_codenet_snip(const _Float16 *restrict v, int n, int a, int b) {
    if (n <= 0 || a <= 0 || b < a) {
        return 0;
    }
    if (b > n) {
        b = n;
    }
    int mp[256];
    for (int i = 0; i < 256; i++) {
        mp[i] = 0;
    }
    int pos = 0;
    while (pos < b) {
        float x = (float)v[pos];
        int key = ((int)(-x)) & 255;
        mp[key]++;
        pos++;
    }
    long long c = 0;
    if ((float)v[0] == (float)v[a - 1]) {
        for (int i = a; i <= b; i++) {
            float x = (float)v[i - 1];
            int key = ((int)(-x)) & 255;
            int nn = mp[key];
            long long comb = 0;
            if (i <= nn) {
                comb = 1;
                for (int k = 1; k <= i; k++) {
                    comb = (comb * (long long)(nn - k + 1)) / (long long)k;
                }
            }
            c += comb;
        }
    } else {
        float pivot = (float)v[a - 1];
        int cnt = 0;
        for (int i = 0; i < b; i++) {
            float x = (float)v[i];
            if (x == pivot) {
                cnt++;
            }
        }
        c = (long long)cnt;
    }
    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_029_codenet_snip(const _Float16 *restrict v, int n, int a, int b) {
    if (n <= 0 || a <= 0 || b < a) {
        return 0;
    }
    if (b > n) {
        b = n;
    }
    int mp[256];
    for (size_t i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e32m8(256 - i);
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(mp + i, vz, vl);
        i += vl;
    }
    int pos = 0;
    while (pos < b) {
        float x = (float)v[pos];
        int key = ((int)(-x)) & 255;
        mp[key]++;
        pos++;
    }
    long long c = 0;
    if ((float)v[0] == (float)v[a - 1]) {
        for (int i = a; i <= b; i++) {
            float x = (float)v[i - 1];
            int key = ((int)(-x)) & 255;
            int nn = mp[key];
            long long comb = 0;
            if (i <= nn) {
                comb = 1;
                for (int k = 1; k <= i; k++) {
                    comb = (comb * (long long)(nn - k + 1)) / (long long)k;
                }
            }
            c += comb;
        }
    } else {
        float pivot = (float)v[a - 1];
        size_t bl = (size_t)b;
        size_t vlmax = __riscv_vsetvl_e16m4(bl);
        vuint32m8_t vcnt = __riscv_vmv_v_x_u32m8(0, vlmax);
        for (size_t i = 0; i < bl;) {
            size_t vl = __riscv_vsetvl_e16m4(bl - i);
            vfloat16m4_t vh = __riscv_vle16_v_f16m4(v + i, vl);
            vfloat32m8_t vf = __riscv_vfwcvt_f_f_v_f32m8(vh, vl);
            vbool4_t meq = __riscv_vmfeq_vf_f32m8_b4(vf, pivot, vl);
            vuint32m8_t inc = __riscv_vmerge_vvm_u32m8(__riscv_vmv_v_x_u32m8(0, vl), __riscv_vmv_v_x_u32m8(1, vl), meq, vl);
            vcnt = __riscv_vadd_vv_u32m8(vcnt, inc, vl);
            i += vl;
        }
        vuint32m1_t red = __riscv_vredsum_vs_u32m8_u32m1(vcnt, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
        c = (long long)(int)__riscv_vmv_x_s_u32m1_u32(red);
    }
    return c;
}
