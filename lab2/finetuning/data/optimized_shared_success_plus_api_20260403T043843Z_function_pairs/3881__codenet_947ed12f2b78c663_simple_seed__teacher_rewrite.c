/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3881
 * Dataset record id: teacher::codenet_947ed12f2b78c663_simple_seed::grounded_direct_v1
 * sample_id: codenet_947ed12f2b78c663_simple_seed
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
long long count_unique_roots(const long long *v, long long n, long long *seen, long long stamp, long long (*find_fn)(long long))
{
    long long count = 0;
    for (long long i = 0; i < n; ++i) {
        long long r = find_fn(v[i]);
        if (seen[r] != stamp) {
            seen[r] = stamp;
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_unique_roots(const long long *v, long long n, long long *seen, long long stamp,
                            long long (*find_fn)(long long))
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vuint64m1_t vcount = __riscv_vmv_v_x_u64m1(0, vlmax);

    long long i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        int64_t roots[vl];
        for (size_t j = 0; j < vl; ++j) {
            roots[j] = (int64_t)find_fn(v[i + (long long)j]);
        }

        const vint64m1_t vroots = __riscv_vle64_v_i64m1(roots, vl);
        const vuint64m1_t voff =
            __riscv_vsll_vx_u64m1(__riscv_vreinterpret_v_i64m1_u64m1(vroots), 3, vl);
        const vint64m1_t vseen = __riscv_vloxei64_v_i64m1((const int64_t *)seen, voff, vl);

        vbool64_t m_update = __riscv_vmsne_vx_i64m1_b64(vseen, stamp, vl);

        const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        for (size_t j = 0; j < vl; ++j) {
            const int64_t rj = roots[j];
            const vbool64_t meq = __riscv_vmseq_vx_i64m1_b64(vroots, rj, vl);
            const vbool64_t mafter = __riscv_vmsgtu_vx_u64m1_b64(vid, (uint64_t)j, vl);
            const vbool64_t mdup = __riscv_vmand_mm_b64(meq, mafter, vl);
            m_update = __riscv_vmand_mm_b64(m_update, __riscv_vmnot_m_b64(mdup, vl), vl);
        }

        const vint64m1_t vstamp = __riscv_vmv_v_x_i64m1(stamp, vl);
        __riscv_vsoxei64_v_i64m1_m(m_update, (int64_t *)seen, voff, vstamp, vl);

        const vuint64m1_t vmatch = __riscv_vmerge_vxm_u64m1(__riscv_vmv_v_x_u64m1(0, vl), 1, m_update, vl);
        vcount = __riscv_vadd_vv_u64m1(vcount, vmatch, vl);

        i += (long long)vl;
    }

    const vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    const vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vcount, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_u64m1_u64(vred);
}
