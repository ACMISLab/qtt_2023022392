/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5187
 * Dataset record id: teacher::codenet_cd7e7b61b44178b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_cd7e7b61b44178b0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int scan_grid_for_digit(const char *a, unsigned char *d, const int *used, int rows, int cols, int ying)
{
    int idx = 0;
    int total = rows * cols;
    while (idx < total) {
        if (d[idx]) {
            d[idx] = 0;
            if (a[idx] >= '0' && a[idx] <= '9' && (a[idx] - '0') == ying && used[ying]) {
                return idx;
            }
        }
        ++idx;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_grid_for_digit(const char *a, unsigned char *d, const int *used, int rows, int cols, int ying)
{
    int idx = 0;
    int total = rows * cols;

    if (total <= 0) {
        return -1;
    }

    if ((unsigned int)ying > 9u || used[ying] == 0) {
        size_t i = 0;
        while (i < (size_t)total) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)total - i);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1((uint8_t *)d + i, vzero, vl);
            i += vl;
        }
        return -1;
    }

    const uint8_t target = (uint8_t)((uint8_t)'0' + (uint8_t)ying);
    const uint8_t *pa = (const uint8_t *)a;
    uint8_t *pd = (uint8_t *)d;

    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));
        vuint8m1_t vd = __riscv_vle8_v_u8m1(pd + (size_t)idx, vl);
        vbool8_t m_nz = __riscv_vmsne_vx_u8m1_b8(vd, 0, vl);
        if (__riscv_vfirst_m_b8(m_nz, vl) < 0) {
            idx += (int)vl;
            continue;
        }

        vuint8m1_t va = __riscv_vle8_v_u8m1(pa + (size_t)idx, vl);
        vbool8_t m_target = __riscv_vmseq_vx_u8m1_b8(va, target, vl);
        vbool8_t m_match = __riscv_vmand_mm_b8(m_nz, m_target, vl);

        if (__riscv_vfirst_m_b8(m_match, vl) < 0) {
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1_m(m_nz, pd + (size_t)idx, vzero, vl);
            idx += (int)vl;
            continue;
        }

        for (size_t k = 0; k < vl; ++k) {
            int pos = idx + (int)k;
            if (pd[pos]) {
                pd[pos] = 0;
                if (pa[pos] == target) {
                    return pos;
                }
            }
        }

        idx += (int)vl;
    }

    return -1;
}
