/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0634
 * Dataset record id: teacher::codenet_02b44f76fcbad885_simple_seed::grounded_direct_v1
 * sample_id: codenet_02b44f76fcbad885_simple_seed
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
void settle_columns_5(int h, int tbl[restrict static h][5]) {
    for (int x = 0; x < 5; ++x) {
        for (int y = h - 1; y >= 0; --y) {
            if (tbl[y][x] == 0) {
                int src = -1;
                for (int y2 = y - 1; y2 >= 0; --y2) {
                    if (src < 0 && tbl[y2][x] != 0) {
                        src = y2;
                    }
                }
                if (src >= 0) {
                    int tmp = tbl[y][x];
                    tbl[y][x] = tbl[src][x];
                    tbl[src][x] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_columns_5(int h, int tbl[restrict static h][5])
{
    if (h <= 0) return;

    const long neg_stride = -(long)(5 * (int)sizeof(int32_t));

    for (int x = 0; x < 5; ++x) {
        int write = h - 1;
        int y = h - 1;

        while (y >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y + 1));
            const int32_t *src = (const int32_t *)(const void *)&tbl[y][x];
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, neg_stride, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t k = __riscv_vcpop_m_b32(nz, vl);

            if (k) {
                vint32m1_t c = __riscv_vcompress_vm_i32m1(v, nz, vl);
                int32_t *dst = (int32_t *)(void *)&tbl[write][x];
                __riscv_vsse32_v_i32m1(dst, neg_stride, c, k);
                write -= (int)k;
            }

            y -= (int)vl;
        }

        y = write;
        while (y >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y + 1));
            int32_t *dst = (int32_t *)(void *)&tbl[y][x];
            __riscv_vsse32_v_i32m1(dst, neg_stride, __riscv_vmv_v_x_i32m1(0, vl), vl);
            y -= (int)vl;
        }
    }
}
