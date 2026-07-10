/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0683
 * Dataset record id: teacher::codenet_0820d997b5cdb4ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_0820d997b5cdb4ba_simple_seed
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
_Bool apply_gravity5(int h, int (*restrict v)[5]) {
    _Bool updated = 0;
    for (int j = 0; j < 5; ++j) {
        int flag = 1;
        while (flag) {
            flag = 0;
            for (int i = h - 2; i >= 0; --i) {
                if (v[i + 1][j] == 0 && v[i][j] != 0) {
                    v[i + 1][j] = v[i][j];
                    v[i][j] = 0;
                    flag = 1;
                    updated = 1;
                }
            }
        }
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool apply_gravity5(int h, int (*restrict v)[5])
{
    _Bool updated = 0;
    if (h <= 1) {
        return 0;
    }

    const long stride_bytes = 5L * (long)sizeof(v[0][0]);

    for (int j = 0; j < 5; ++j) {
        _Bool saw_zero = 0;
        for (int i = h - 1; i >= 0; --i) {
            int val = v[i][j];
            if (val == 0) {
                saw_zero = 1;
            } else if (saw_zero) {
                updated = 1;
                break;
            }
        }

        int write = h - 1;
        for (int i = h - 1; i >= 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));
            vint32m1_t vin = __riscv_vlse32_v_i32m1(&v[i][j], -stride_bytes, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(m, vl);

            if (cnt) {
                vint32m1_t vc = __riscv_vcompress_vm_i32m1(vin, m, vl);
                size_t vl_store = __riscv_vsetvl_e32m1(cnt);
                __riscv_vsse32_v_i32m1(&v[write][j], -stride_bytes, vc, vl_store);
                write -= (int)cnt;
            }

            i -= (int)vl;
        }

        for (int i = 0; i <= write; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(write + 1 - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(&v[i][j], stride_bytes, vzero, vl);
            i += (int)vl;
        }
    }

    return updated;
}
