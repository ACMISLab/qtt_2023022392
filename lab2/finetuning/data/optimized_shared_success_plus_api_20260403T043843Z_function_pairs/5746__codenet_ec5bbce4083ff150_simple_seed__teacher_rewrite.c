/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5746
 * Dataset record id: teacher::codenet_ec5bbce4083ff150_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec5bbce4083ff150_simple_seed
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
void simple_seed(_Bool a[restrict static 246913]) {
    for (int i = 0; i < 246913; ++i) {
        a[i] = 1;
    }
    a[0] = 0;
    a[1] = 0;
    for (int i = 2; i < 246913; ++i) {
        if (a[i]) {
            for (int j = i * 2; j < 246913; j += i) {
                a[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(_Bool a[restrict static 246913])
{
    const int n = 246913;
    uint8_t *pa = (uint8_t *)(void *)a;

    int i = 0;
    while (i < n && (((uintptr_t)(const void *)(a + i)) & 3u) != 0u) {
        a[i] = 1;
        ++i;
    }

    int remaining = n - i;
    int n32 = remaining >> 2;
    int rem = remaining & 3;

    if (n32 > 0) {
        int32_t __attribute__((may_alias)) *p32 =
            (int32_t __attribute__((may_alias)) *)(void *)(a + i);

        const int32_t word_ones = (int32_t)0x01010101u;

        int w = 0;
        while (w < n32) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n32 - w));
            vint32m1_t v = __riscv_vmv_v_x_i32m1(word_ones, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p32 + w), v, vl);
            w += (int)vl;
        }

        i += (n32 << 2);
    }

    for (int t = 0; t < rem; ++t) {
        a[i + t] = 1;
    }

    a[0] = 0;
    a[1] = 0;

    for (int p = 2; p < n; ++p) {
        if (a[p]) {
            int j = p + p;
            while (j < n) {
                const int cnt = (n - j + p - 1) / p;
                const size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);

                const vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vuint32m4_t idx = __riscv_vmul_vx_u32m4(vid, (uint32_t)p, vl);
                idx = __riscv_vadd_vx_u32m4(idx, (uint32_t)j, vl);

                const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsuxei32_v_u8m1(pa, idx, vzero, vl);

                j += p * (int)vl;
            }
        }
    }
}
