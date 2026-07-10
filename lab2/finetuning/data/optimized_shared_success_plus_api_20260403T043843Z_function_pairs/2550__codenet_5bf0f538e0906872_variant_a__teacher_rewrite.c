/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2550
 * Dataset record id: teacher::codenet_5bf0f538e0906872_variant_a::grounded_direct_v1
 * sample_id: codenet_5bf0f538e0906872_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int walk_capacity_graph_scalar(const int *capacities,
                               int n,
                               int row_stride,
                               int start,
                               unsigned char *checked,
                               int *queue,
                               int *visit_order,
                               int *parent,
                               long long *capacity_sum) {
    if (n <= 0 || row_stride < n || start < 0 || start >= n) {
        if (capacity_sum) {
            *capacity_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        checked[i] = 0;
        parent[i] = -1;
    }

    int head = 0;
    int tail = 0;
    int visited = 0;
    long long sum = 0;

    checked[start] = 1;
    parent[start] = start;
    queue[tail++] = start;

    while (head < tail) {
        int last = queue[head++];
        visit_order[visited++] = last;

        const int *row = capacities + last * row_stride;
        for (int next = 0; next < n; ++next) {
            int cap = row[next];
            if (cap <= 0 || checked[next]) {
                continue;
            }
            checked[next] = 1;
            parent[next] = last;
            queue[tail++] = next;
            sum += (long long)cap;
        }
    }

    if (capacity_sum) {
        *capacity_sum = sum;
    }
    return visited;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int walk_capacity_graph_scalar(const int *capacities, int n, int row_stride, int start, unsigned char *checked, int *queue, int *visit_order, int *parent, long long *capacity_sum)
{
    if (n <= 0 || row_stride < n || start < 0 || start >= n) {
        if (capacity_sum) {
            *capacity_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        checked[i] = 0;
        parent[i] = -1;
    }

    int head = 0;
    int tail = 0;
    int visited = 0;
    long long sum = 0;

    checked[start] = 1;
    parent[start] = start;
    queue[tail++] = start;

    while (head < tail) {
        int last = queue[head++];
        visit_order[visited++] = last;

        const int *row = capacities + (int64_t)last * (int64_t)row_stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int next = 0; next < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - next));

            vint32m1_t vcap = __riscv_vle32_v_i32m1((const int32_t *)(row + next), vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcap, 0, vl);

            vuint8mf4_t vchk = __riscv_vle8_v_u8mf4((const uint8_t *)(checked + next), vl);
            vbool32_t munchecked = __riscv_vmseq_vx_u8mf4_b32(vchk, 0, vl);
            vbool32_t maccept = __riscv_vmand_mm_b32(mpos, munchecked, vl);

            vint64m2_t vcap64 = __riscv_vwadd_vx_i64m2(vcap, 0, vl);
            vsum = __riscv_vadd_vv_i64m2_m(maccept, vsum, vcap64, vl);

            vuint8mf4_t vone8 = __riscv_vmv_v_x_u8mf4(1, vl);
            __riscv_vse8_v_u8mf4_m(maccept, (uint8_t *)(checked + next), vone8, vl);

            vint32m1_t vlast = __riscv_vmv_v_x_i32m1(last, vl);
            __riscv_vse32_v_i32m1_m(maccept, (int32_t *)(parent + next), vlast, vl);

            size_t cnt = __riscv_vcpop_m_b32(maccept, vl);
            if (cnt != 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)next, vl);
                vuint32m1_t vq = __riscv_vcompress_vm_u32m1(vidx, maccept, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(queue + tail), vq, cnt);
                tail += (int)cnt;
            }

            next += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
        sum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (capacity_sum) {
        *capacity_sum = sum;
    }
    return visited;
}
