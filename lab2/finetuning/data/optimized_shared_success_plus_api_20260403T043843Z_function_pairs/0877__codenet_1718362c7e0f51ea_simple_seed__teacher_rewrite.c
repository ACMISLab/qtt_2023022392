/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0877
 * Dataset record id: teacher::codenet_1718362c7e0f51ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_1718362c7e0f51ea_simple_seed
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
int solve(int n, int p, int *restrict t) {
    if (n <= 0 || t == 0) return -1;

    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        t[i] = 0;
    }

    int result = -1;
    int done = 0;
    for (int i = 0; !done; i = (i + 1) % n) {
        if (p == 0) {
            cnt -= (t[i] > 0);
            p = t[i];
            t[i] = 0;
        } else {
            cnt += (t[i] == 0);
            t[i] = t[i] + 1;
            p = p - 1;

            int hit = (p == 0) && (cnt == 1);
            result = hit ? i : result;
            done = done || hit;
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, int p, int *restrict t)
{
    if (n <= 0 || t == 0)
        return -1;

    {
        int i = 0;
        int32_t *base = (int32_t *)t;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(base + i, vz, vl);
            i += (int)vl;
        }
    }

    int cnt = 0;
    int result = -1;
    int done = 0;

    for (int i = 0; !done; i = (i + 1) % n) {
        if (p == 0) {
            cnt -= (t[i] > 0);
            p = t[i];
            t[i] = 0;
        } else {
            cnt += (t[i] == 0);
            t[i] = t[i] + 1;
            p = p - 1;

            int hit = (p == 0) && (cnt == 1);
            result = hit ? i : result;
            done = done || hit;
        }
    }

    return result;
}
