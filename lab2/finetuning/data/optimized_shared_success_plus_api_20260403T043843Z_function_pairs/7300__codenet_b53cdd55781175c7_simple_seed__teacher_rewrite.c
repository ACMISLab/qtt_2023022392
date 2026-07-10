/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7300
 * Dataset record id: teacher::codenet_b53cdd55781175c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_b53cdd55781175c7_simple_seed
 * split: test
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
void addBIT(int i, int n, long long delta, long long *bit){
    while (i <= n) {
        bit[i] += delta;
        i += i & -i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void addBIT(int i, int n, long long delta, long long *bit)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    const int64_t d = (int64_t)delta;

    uint64_t offsets[64];
    size_t cnt = 0;
    int idx = i;
    while ((idx <= n) && (cnt < (sizeof(offsets) / sizeof(offsets[0])))) {
        offsets[cnt++] = (uint64_t)(unsigned)idx * (uint64_t)sizeof(*bit);
        idx += idx & -idx;
    }

    const int8_t *base_r = (const int8_t *)bit;
    int8_t *base_w = (int8_t *)bit;

    size_t pos = 0;
    while (pos < cnt) {
        size_t vl = __riscv_vsetvl_e64m1(cnt - pos);
        vuint64m1_t vidx = __riscv_vle64_v_u64m1(offsets + pos, vl);
        vint64m1_t v = __riscv_vluxei64_v_i64m1((const int64_t *)base_r, vidx, vl);
        v = __riscv_vadd_vx_i64m1(v, d, vl);
        __riscv_vsuxei64_v_i64m1((int64_t *)base_w, vidx, v, vl);
        pos += vl;
    }
}
