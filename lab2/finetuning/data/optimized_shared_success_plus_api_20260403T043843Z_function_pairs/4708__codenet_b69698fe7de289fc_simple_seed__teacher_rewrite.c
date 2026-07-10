/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4708
 * Dataset record id: teacher::codenet_b69698fe7de289fc_simple_seed::grounded_direct_v1
 * sample_id: codenet_b69698fe7de289fc_simple_seed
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
int partition_scan_step(const int *restrict x, int pivot, int *restrict i, int *restrict j) {
    while (x[*i] < pivot) {
        (*i)++;
    }
    while (pivot < x[*j]) {
        (*j)--;
    }
    return *i >= *j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_scan_step(const int *restrict x, int pivot, int *restrict i, int *restrict j)
{
    int ii = *i;
    int jj = *j;

    for (;;) {
        int avail = jj - ii + 1;
        if (avail <= 0) {
            break;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)avail);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)x + ii, vl);
        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vx, pivot, vl);
        long pos = __riscv_vfirst_m_b32(ge, vl);

        if (pos < 0) {
            ii += (int)vl;
            continue;
        }
        ii += (int)pos;
        break;
    }

    for (;;) {
        int avail = jj - ii + 1;
        if (avail <= 0) {
            break;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)avail);
        int start = jj - (int)vl + 1;

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)x + start, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t rid = __riscv_vrsub_vx_u32m1(vid, (uint32_t)(vl - 1), vl);
        vint32m1_t vrev = __riscv_vrgather_vv_i32m1(vx, rid, vl);

        vbool32_t le = __riscv_vmsle_vx_i32m1_b32(vrev, pivot, vl);
        long pos = __riscv_vfirst_m_b32(le, vl);

        if (pos < 0) {
            jj -= (int)vl;
            continue;
        }
        jj = start + ((int)vl - 1 - (int)pos);
        break;
    }

    *i = ii;
    *j = jj;
    return ii >= jj;
}
