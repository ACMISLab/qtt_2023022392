/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4776
 * Dataset record id: teacher::codenet_b9aac8b0ce1844c9_variant_a::grounded_direct_v1
 * sample_id: codenet_b9aac8b0ce1844c9_variant_a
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
long long augment_residual_path(
    int n,
    int source,
    int sink,
    long long flow_limit,
    const int *head,
    const int *to,
    const int *next,
    const int *rev,
    long long *cap,
    int *parent_edge,
    int *stack,
    int *iter,
    unsigned char *used
) {
    int i;
    int top = 0;

    if (n <= 0 || flow_limit <= 0) return 0LL;
    if (source < 0 || source >= n || sink < 0 || sink >= n) return 0LL;
    if (source == sink) return flow_limit;

    for (i = 0; i < n; ++i) {
        used[i] = 0;
        parent_edge[i] = -1;
        iter[i] = head[i];
    }

    used[source] = 1;
    stack[0] = source;

    while (top >= 0) {
        int v = stack[top];
        int e = iter[v];

        if (v == sink) break;

        while (e != -1) {
            int nv = to[e];
            if (!used[nv] && cap[e] > 0) break;
            e = next[e];
        }

        if (e == -1) {
            --top;
            continue;
        }

        iter[v] = next[e];
        {
            int nv = to[e];
            parent_edge[nv] = e;
            used[nv] = 1;
            iter[nv] = head[nv];
            stack[++top] = nv;
        }
    }

    if (!used[sink]) return 0LL;

    {
        long long pushed = flow_limit;
        int v = sink;

        while (v != source) {
            int e = parent_edge[v];
            if (e < 0) return 0LL;
            if (cap[e] < pushed) pushed = cap[e];
            v = to[rev[e]];
        }

        v = sink;
        while (v != source) {
            int e = parent_edge[v];
            cap[e] -= pushed;
            cap[rev[e]] += pushed;
            v = to[rev[e]];
        }

        return pushed;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long augment_residual_path(int n, int source, int sink, long long flow_limit, const int *head, const int *to, const int *next, const int *rev, long long *cap, int *parent_edge, int *stack, int *iter, unsigned char *used)
{
    int top = 0;

    if (n <= 0 || flow_limit <= 0) return 0LL;
    if (source < 0 || source >= n || sink < 0 || sink >= n) return 0LL;
    if (source == sink) return flow_limit;

    for (int i = 0; i < n; ) {
        size_t vl32 = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vhead = __riscv_vle32_v_i32m1((const int32_t *)(head + i), vl32);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl32);
        __riscv_vse32_v_i32m1((int32_t *)(iter + i), vhead, vl32);
        __riscv_vse32_v_i32m1((int32_t *)(parent_edge + i), vneg1, vl32);

        size_t vl8 = __riscv_vsetvl_e8m1(vl32);
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl8);
        __riscv_vse8_v_u8m1((uint8_t *)(used + i), vz, vl8);

        i += (int)vl32;
    }

    used[source] = 1;
    stack[0] = source;

    while (top >= 0) {
        int v = stack[top];
        int e = iter[v];

        if (v == sink) break;

        while (e != -1) {
            int nv = to[e];
            if (!used[nv] && cap[e] > 0) break;
            e = next[e];
        }

        if (e == -1) {
            --top;
            continue;
        }

        iter[v] = next[e];
        {
            int nv = to[e];
            parent_edge[nv] = e;
            used[nv] = 1;
            iter[nv] = head[nv];
            stack[++top] = nv;
        }
    }

    if (!used[sink]) return 0LL;

    {
        long long pushed = flow_limit;
        int v = sink;

        while (v != source) {
            int e = parent_edge[v];
            if (e < 0) return 0LL;
            if (cap[e] < pushed) pushed = cap[e];
            v = to[rev[e]];
        }

        v = sink;
        while (v != source) {
            int e = parent_edge[v];
            cap[e] -= pushed;
            cap[rev[e]] += pushed;
            v = to[rev[e]];
        }

        return pushed;
    }
}
