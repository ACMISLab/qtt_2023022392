/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0702
 * Dataset record id: teacher::codenet_09bb815f9fb21154_simple_seed::grounded_direct_v1
 * sample_id: codenet_09bb815f9fb21154_simple_seed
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
int count_paths_grid(int h, int w, const int *mas, int *cnted) {
    if (h <= 0 || w <= 0) return 0;

    cnted[0] = mas[0] ? 1 : 0;

    for (int j = 1; j < w; ++j) {
        if (mas[j]) cnted[j] = cnted[j - 1];
        else cnted[j] = 0;
    }

    for (int i = 1; i < h; ++i) {
        int row = i * w;

        if (mas[row]) cnted[row] = cnted[row - w];
        else cnted[row] = 0;

        for (int j = 1; j < w; ++j) {
            int p = row + j;
            if (mas[p]) cnted[p] = cnted[p - w] + cnted[p - 1];
            else cnted[p] = 0;
        }
    }

    return cnted[h * w - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_paths_grid(int h, int w, const int *mas, int *cnted)
{
    if (h <= 0 || w <= 0) return 0;

    const int32_t *mas32 = (const int32_t *)mas;
    int32_t *cnt32 = (int32_t *)cnted;

    if (mas32[0]) {
        int k = 0;
        while (k < w && mas32[k]) ++k;

        int idx = 0;
        while (idx < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - idx));
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(cnt32 + idx, v1, vl);
            idx += (int)vl;
        }
        while (idx < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - idx));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(cnt32 + idx, v0, vl);
            idx += (int)vl;
        }
    } else {
        int idx = 0;
        while (idx < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - idx));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(cnt32 + idx, v0, vl);
            idx += (int)vl;
        }
    }

    for (int i = 1; i < h; ++i) {
        int row = i * w;
        int prev = row - w;

        int j = 0;
        while (j < w) {
            if (!mas32[row + j]) {
                int z = j;
                while (j < w && !mas32[row + j]) ++j;
                int len = j - z;

                int t = 0;
                while (t < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - t));
                    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1(cnt32 + row + z + t, v0, vl);
                    t += (int)vl;
                }
                continue;
            }

            int s = j;
            while (j < w && mas32[row + j]) ++j;
            int L = j - s;
            int32_t carry = 0;
            int t = 0;
            while (t < L) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(L - t));
                vint32m1_t vup = __riscv_vle32_v_i32m1(cnt32 + prev + s + t, vl);

                vint32m1_t scan = vup;
                for (size_t shift = 1; shift < vl; shift <<= 1) {
                    vint32m1_t shifted = __riscv_vmv_v_x_i32m1(0, vl);
                    shifted = __riscv_vslideup_vx_i32m1(shifted, scan, shift, vl);
                    scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
                }

                if (carry != 0) {
                    scan = __riscv_vadd_vx_i32m1(scan, carry, vl);
                }

                __riscv_vse32_v_i32m1(cnt32 + row + s + t, scan, vl);
                carry = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(scan, vl - 1, vl));
                t += (int)vl;
            }
        }
    }

    return cnted[h * w - 1];
}
