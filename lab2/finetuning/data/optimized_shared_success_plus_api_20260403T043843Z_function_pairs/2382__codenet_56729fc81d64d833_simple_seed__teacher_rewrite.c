/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2382
 * Dataset record id: teacher::codenet_56729fc81d64d833_simple_seed::grounded_direct_v1
 * sample_id: codenet_56729fc81d64d833_simple_seed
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
int clear_segment_and_score(int *row, int st, int count, int base) {
    int hits = 0;
    int end = st + count;
    for (int j = st; j < end; ++j) {
        int v = row[j];
        int m = (v == base);
        row[j] = m ? 0 : v;
        hits += m;
    }
    return (hits > 0) * (base * count);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_segment_and_score(int *row, int st, int count, int base)
{
    int end = st + count;
    if (st >= end) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);

    vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzeros;

    size_t total = (size_t)(end - st);
    size_t n_full = (total / vlmax) * vlmax;
    size_t idx = (size_t)st;
    size_t idx_end = idx + n_full;

    for (; idx < idx_end; idx += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + idx), vlmax);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)base, vlmax);

        __riscv_vse32_v_i32m1((int32_t *)(row + idx), __riscv_vmerge_vxm_i32m1(v, 0, m, vlmax), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmerge_vxm_i32m1(vzeros, 1, m, vlmax), vlmax);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzeros, vlmax);
    int32_t hits32 = 0;
    __riscv_vse32_v_i32m1(&hits32, red, vl1);
    int hits = (int)hits32;

    for (int j = (int)idx_end; j < end; ++j) {
        int v = row[j];
        int m = (v == base);
        row[j] = m ? 0 : v;
        hits += m;
    }

    return (hits > 0) * (base * count);
}
