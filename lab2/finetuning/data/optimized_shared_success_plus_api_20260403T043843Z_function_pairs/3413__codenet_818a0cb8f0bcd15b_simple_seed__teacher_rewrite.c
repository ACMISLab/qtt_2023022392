/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3413
 * Dataset record id: teacher::codenet_818a0cb8f0bcd15b_simple_seed::grounded_direct_v1
 * sample_id: codenet_818a0cb8f0bcd15b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed_function(int h, int w, const char *field, int *d, int *q) {
    int hp = 1;
    int cnt = 0;

    for (int i = 0; i < h * w; i++) {
        if (field[i] == 'S') {
            q[cnt++] = i;
            d[i] = 0;
        }
    }

    int head = 0;
    while (head < cnt) {
        int p = q[head++];
        hp += (d[p] == 0);
    }

    return hp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_function(int h, int w, const char *field, int *d, int *q)
{
    int hp = 1;
    int cnt = 0;

    int hw = h * w;
    if (hw > 0) {
        const uint8_t *f = (const uint8_t *)field;
        int i = 0;
        while (i < hw) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(hw - i));

            vuint8m1_t v = __riscv_vle8_v_u8m1(f + i, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);

            vuint32m4_t vidx = __riscv_vid_v_u32m4(vl);
            vuint32m4_t pos = __riscv_vadd_vx_u32m4(vidx, (uint32_t)i, vl);
            vuint32m4_t byte_off = __riscv_vmul_vx_u32m4(pos, (uint32_t)sizeof(int32_t), vl);

            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vsuxei32_v_i32m4_m(m, (int32_t *)d, byte_off, vzero, vl);

            size_t k = __riscv_vcpop_m_b8(m, vl);
            if (k) {
                vuint32m4_t packed = __riscv_vcompress_vm_u32m4(pos, m, vl);
                size_t vl_store = __riscv_vsetvl_e32m4(k);
                __riscv_vse32_v_u32m4((uint32_t *)(q + cnt), packed, vl_store);
                cnt += (int)k;
            }

            i += (int)vl;
        }
    }

    int head = 0;
    while (head < cnt) {
        int p = q[head++];
        hp += (d[p] == 0);
    }

    return hp;
}
