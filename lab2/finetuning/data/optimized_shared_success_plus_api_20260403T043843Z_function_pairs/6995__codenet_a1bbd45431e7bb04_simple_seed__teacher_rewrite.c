/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6995
 * Dataset record id: teacher::codenet_a1bbd45431e7bb04_simple_seed::grounded_direct_v1
 * sample_id: codenet_a1bbd45431e7bb04_simple_seed
 * split: val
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
int simple_seed_step(const int *restrict num, int L, int maxnum,
                     int *restrict kisyutu, int *restrict kisyutu_size,
                     int *restrict ans) {
    int minnum = 0;
    for (int i = 0; i < L; ++i) {
        minnum = minnum * 10 + num[i];
    }

    int sa = maxnum - minnum;
    int size = *kisyutu_size;
    int found = 0;
    int found_idx = 0;

    for (int i = 0; i < size; ++i) {
        int match = (kisyutu[i] == sa);
        int take = match & (1 - found);
        found_idx = take ? i : found_idx;
        found |= match;
    }

    if (found) {
        ans[0] = found_idx;
        ans[1] = sa;
        ans[2] = size - found_idx;
        return 1;
    }

    kisyutu[size] = sa;
    *kisyutu_size = size + 1;
    ans[0] = -1;
    ans[1] = sa;
    ans[2] = *kisyutu_size;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_step(const int *restrict num, int L, int maxnum, int *restrict kisyutu, int *restrict kisyutu_size, int *restrict ans)
{
    int minnum = 0;
    for (int i = 0; i < L; ++i) {
        minnum = minnum * 10 + num[i];
    }

    int sa = maxnum - minnum;
    int size = *kisyutu_size;
    int found = 0;
    int found_idx = 0;

    for (int i = 0; i < size && !found; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));
        vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(kisyutu + i), vl);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vk, (int32_t)sa, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);

        long pos = __riscv_vfirst_m_b32(meq, vl);
        if (pos >= 0) {
            found = 1;
            found_idx = i + (int)pos;
        }

        i += (int)vl;
    }

    if (found) {
        ans[0] = found_idx;
        ans[1] = sa;
        ans[2] = size - found_idx;
        return 1;
    }

    kisyutu[size] = sa;
    *kisyutu_size = size + 1;
    ans[0] = -1;
    ans[1] = sa;
    ans[2] = *kisyutu_size;
    return 0;
}
