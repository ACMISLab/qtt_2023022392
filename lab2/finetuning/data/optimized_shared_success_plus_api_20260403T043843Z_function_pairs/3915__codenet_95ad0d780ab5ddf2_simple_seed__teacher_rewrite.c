/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3915
 * Dataset record id: teacher::codenet_95ad0d780ab5ddf2_simple_seed::grounded_direct_v1
 * sample_id: codenet_95ad0d780ab5ddf2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void update_value_by_pairs(int *num, int a, const int *chg, int n)
{
    int value = num[a];
    for (int i = 0; i < n; i++)
    {
        if (value == chg[i * 2])
        {
            num[a] = chg[i * 2 + 1];
            break;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_value_by_pairs(int *num, int a, const int *chg, int n)
{
    int value = num[a];
    if (n <= 0) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *key_base = (const int32_t *)(chg + 2 * i);

        vint32m1_t vkeys = __riscv_vlse32_v_i32m1(key_base, byte_stride, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vkeys, value, vl);

        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) {
            int idx = i + (int)pos;
            num[a] = chg[idx * 2 + 1];
            return;
        }

        i += (int)vl;
    }
}
