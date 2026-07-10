/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4500
 * Dataset record id: teacher::codenet_ada1a33ad98f4cbf_simple_seed::grounded_direct_v1
 * sample_id: codenet_ada1a33ad98f4cbf_simple_seed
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
int bfs_init_simple(const char *field, int *ans, int h, int w, int num) {
    int total = h * w;
    int g_index = -1;
    for (int i = 0; i < total; ++i) {
        ans[i] = 2147483647;
        if (field[i] == (char)(num + '0')) {
            g_index = i;
        }
    }
    return g_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_init_simple(const char *field, int *ans, int h, int w, int num)
{
    int total = h * w;

    int32_t *ans32 = (int32_t *)ans;
    int remaining = total;
    int idx = 0;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)2147483647, vl);
        __riscv_vse32_v_i32m1(ans32 + idx, vfill, vl);
        idx += (int)vl;
        remaining -= (int)vl;
    }

    int g_index = -1;
    unsigned char target = (unsigned char)(num + '0');
    int i = total;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)i);
        const unsigned char *base = (const unsigned char *)field + (ptrdiff_t)(i - 1);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, (ptrdiff_t)-1, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            g_index = (i - 1) - (int)pos;
            break;
        }
        i -= (int)vl;
    }
    return g_index;
}
