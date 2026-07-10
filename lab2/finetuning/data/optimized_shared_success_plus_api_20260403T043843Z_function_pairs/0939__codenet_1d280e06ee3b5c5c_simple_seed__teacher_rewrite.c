/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0939
 * Dataset record id: teacher::codenet_1d280e06ee3b5c5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d280e06ee3b5c5c_simple_seed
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
int dec(const char *s, const int *z) {
    int ans = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        if (s[i] >= 'a' && s[i] <= 'z') {
            ans += z[s[i] - 'a'];
        } else if (s[i] >= '0' && s[i] <= '9' && s[i + 1] >= 'a' && s[i + 1] <= 'z') {
            ans += (s[i] - '0') * z[s[i + 1] - 'a'];
            ++i;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dec(const char *s, const int *z)
{
    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = vzero;

    int32_t buf[vl];
    size_t buf_count = 0;

    for (int i = 0; s[i] != '\0';) {
        unsigned char c = (unsigned char)s[i];

        if (c >= (unsigned char)'a' && c <= (unsigned char)'z') {
            buf[buf_count++] = (int32_t)z[(int)(c - (unsigned char)'a')];
            ++i;
        } else if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            unsigned char c1 = (unsigned char)s[i + 1];
            if (c1 >= (unsigned char)'a' && c1 <= (unsigned char)'z') {
                buf[buf_count++] = (int32_t)(c - (unsigned char)'0') * (int32_t)z[(int)(c1 - (unsigned char)'a')];
                i += 2;
            } else {
                ++i;
            }
        } else {
            ++i;
        }

        if (buf_count == vl) {
            const vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            buf_count = 0;
        }
    }

    if (buf_count) {
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, buf_count, vl);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)buf, vl);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    int32_t ans32 = 0;
    __riscv_vse32_v_i32m1(&ans32, red, vl1);
    return (int)ans32;
}
