/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6362
 * Dataset record id: teacher::codenet_7a9fa2fea57fe71b_simple_seed::skeleton_first_v1
 * sample_id: codenet_7a9fa2fea57fe71b_simple_seed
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
void apply_gravity_simple(const int marked[restrict static 10][5], int stage[restrict static 10][5]) {
    for (int x = 0; x < 5; ++x) {
        int pos = 9;
        for (int y = 9; y >= 0; --y) {
            int keep = (marked[y][x] == 0);
            stage[pos][x] = keep ? stage[y][x] : stage[pos][x];
            pos -= keep;
        }
        for (int y = pos; y >= 0; --y) {
            stage[y][x] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity_simple(const int marked[restrict static 10][5], int stage[restrict static 10][5])
{
    int32_t stage_in[50];
    const int32_t *src = (const int32_t *)&stage[0][0];
    int32_t *tmp = (int32_t *)stage_in;

    {
        size_t n = 50;
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(tmp + i, v, vl);
            i += vl;
        }
    }

    {
        size_t n = 50;
        size_t i = 0;
        int32_t *dst = (int32_t *)&stage[0][0];
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(dst + i, vneg1, vl);
            i += vl;
        }
    }

    {
        ptrdiff_t col_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);
        size_t vl10 = __riscv_vsetvl_e32m1(10);
        if (vl10 == 10) {
            for (int x = 0; x < 5; ++x) {
                const int32_t *mcol = (const int32_t *)&marked[0][x];
                const int32_t *scol = stage_in + x;
                vint32m1_t vmark = __riscv_vlse32_v_i32m1(mcol, col_stride, vl10);
                vbool32_t keep = __riscv_vmseq_vx_i32m1_b32(vmark, 0, vl10);

                vint32m1_t vvals = __riscv_vlse32_v_i32m1(scol, col_stride, vl10);
                vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vvals, keep, vl10);
                size_t cnt = __riscv_vcpop_m_b32(keep, vl10);
                if (cnt) {
                    int start = 10 - (int)cnt;
                    int32_t *dst = (int32_t *)&stage[start][x];
                    size_t vl = __riscv_vsetvl_e32m1(cnt);
                    __riscv_vsse32_v_i32m1(dst, col_stride, vcomp, vl);
                }
            }
        } else {
            for (int x = 0; x < 5; ++x) {
                int pos = 9;
                for (int y = 9; y >= 0; --y) {
                    if (marked[y][x] == 0) {
                        stage[pos][x] = (int)stage_in[y * 5 + x];
                        --pos;
                    }
                }
            }
        }
    }
}
