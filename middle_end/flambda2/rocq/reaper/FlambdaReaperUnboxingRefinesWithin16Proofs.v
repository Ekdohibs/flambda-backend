(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin16Spec.v.

   [rebuild_unbox_unit_flow3_ret_refines_cc]: the fragment read off the
   unit's own analysis holds that read off the first rebuilt unit's, the
   return continuation of the unit described in both
   ([calls_mono_f3] of FlambdaReaperUnboxingRefinesUnitFlowProofs.v, for
   any description of the continuations), and that holds the fragment of
   FlambdaReaperUnboxingRefinesNeverSpec.v ([calls_in_never]). From that
   description the two rebuilds are related
   (FlambdaReaperUnboxingRefinesWithin16UcProofs.ret_uc), the second
   rebuilt from the decision [Keep Value] of the return continuation,
   which gives the same term
   (FlambdaReaperUnboxingRefinesWithin16ExtProofs.rebuild_u_ext). The
   relation describes the return continuation [r] of the unit as a
   continuation of one parameter of kind [Value] kept with a use, so the
   two rebuilt units are run from a continuation environment that binds
   [r] to a handler of one parameter [x], plain (neither unboxed nor dead:
   [exists_plain2]), that gives it to [r] ([ret_conts_rel]); the flow of
   that run is that of the run on its own, as
   FlambdaReaperUnboxingRefinesReach3Proofs.v proves it of the first
   rebuilt unit; and refinement of those runs is refinement of the runs
   on their own, where the first rebuilt unit, well-kinded, exits by [r]
   with one value of kind [Value]
   (FlambdaReaperUnboxingRefinesWithin16UnderProofs.v).
   ([ret_tables_core], from the fragment of
   FlambdaReaperUnboxingRefinesNeverSpec.v; the fragment read off the
   unit's own analysis with [calls_mono_n] for
   [calls_unboxing_unit_never_ret_nr]).
   [rebuild_unbox_unit_flow3_ret_refines_observably] composes it with
   FlambdaReaperCallingConventionsProofs.rebuild_cc_refines_observably_local,
   as FlambdaReaperUnboxingRefinesReach3Proofs.v does; the statements of
   the class, with the tables of the first rebuilt unit pulled from the
   unit's (FlambdaReaperUnboxingRefinesWithin14Proofs.positions_closed,
   [positions_used_reach_covered]) where the moved facts are within the
   unit's (FlambdaReaperUnboxingRefinesWithin15Proofs.cc_positions_within),
   as FlambdaReaperUnboxingRefinesWithin15Proofs.v does. The examples are
   computed, and refine by the statements. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperLeast
  FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesOverSpec
  FlambdaReaperUnboxingRefinesOver1Spec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesReachProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesOver2Proofs
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaWellKindedSpec FlambdaWellKindedProofs
  FlambdaReaperUnboxingRefinesWithin16Spec
  FlambdaReaperUnboxingRefinesWithin16ExtProofs
  FlambdaReaperUnboxingRefinesWithin16UnderProofs
  FlambdaReaperUnboxingRefinesWithin16UcProofs
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin14Proofs
  FlambdaReaperUnboxingRefinesWithin15Proofs.
Import ListNotations.

Import FlambdaReaperFlowProofs.

(* A variable that is neither unboxed, nor a field of one, nor dead. *)
Lemma exists_plain2 (M : list (node * unboxed_fields))
    (dead : list variable) :
  ∃ x : variable, plain2 M dead x = true.
Proof.
  set (keys := flat_map (fun p : node * unboxed_fields =>
                           match fst p with
                           | Node_variable z => [z]
                           | _ => []
                           end) M).
  set (L := dead ++ field_variables M ++ keys).
  exists (Pos.succ (fold_right Pos.max 1%positive L)).
  set (x := Pos.succ (fold_right Pos.max 1%positive L)).
  assert (Hnot : ∀ z : variable, z ∈ L -> z <> x).
  { intros z Hz ->. pose proof (fold_max_le L x Hz) as Hle. unfold x in Hle.
    lia. }
  assert (Hamong : ∀ l : list variable, incl l L -> among x l = false).
  { intros l Hl. destruct (among x l) eqn:Ha; [ | reflexivity ].
    apply among_In in Ha. exfalso. exact (Hnot x (Hl x Ha) eq_refl). }
  unfold plain2, plain_variable.
  rewrite (Hamong (field_variables M)), (Hamong dead)
    by (intros z Hz; unfold L; apply in_or_app;
        first [ left; exact Hz
              | right; apply in_or_app; left; exact Hz ]).
  destruct (Keyed.is_bound node_eqb (Node_variable x) M) eqn:Hb;
    [ | reflexivity ].
  exfalso. rewrite keyed_is_bound_among in Hb.
  unfold Keyed.among in Hb. apply existsb_exists in Hb as (n & Hn & Heq).
  apply node_eqb_eq in Heq. subst n.
  apply in_map_iff in Hn as ([n fields] & Hn & Hin). cbn [fst] in Hn.
  subst n. apply (Hnot x); [ | reflexivity ].
  unfold L. apply in_or_app. right. apply in_or_app. right.
  unfold keys. apply in_flat_map. exists (Node_variable x, fields).
  split; [ exact Hin | left; reflexivity ].
Qed.

(* The handler that the return continuation is bound to, related to
   itself at one parameter of kind [Value] kept with a use. *)
Lemma ret_conts_rel (M : list (node * unboxed_fields)) (dead : list variable)
    (CS : code_id -> option code_shape) (NR : code_id -> bool)
    (RCH : bool -> variable -> code_id -> Prop) (OV REM : code_id -> Prop)
    (r : continuation) (x : variable) :
  plain2 M dead x = true ->
  conts_rel M dead CS NR RCH OV REM [(r, Kshape [Psh_plain] [Value] true)]
    (ret_base r x) (ret_base r x).
Proof.
  intros Hx. apply conts_rel_cons; [ | apply conts_rel_nil ].
  assert (Hac : ac_rel2 M dead [] (ret_ac r x) (ret_ac r x)).
  { split; [ reflexivity | split; [ reflexivity | split ] ].
    - apply args_rel2_beyond.
      change (plain2 M dead x && true = true). rewrite Hx. reflexivity.
    - cbn. discriminate. }
  pose proof (uc_apply_cont M dead CS NR RCH OV REM [] (ret_ac r x)
                (ret_ac r x) Hac) as Huc.
  exact (FlambdaReaperUnboxingRefinesCallsSimProofs.cont_rel_closure M dead
           CS NR RCH OV REM (Kshape [Psh_plain] [Value] true) [Psh_plain]
           [(x, Value)] [(x, Value)] (make_handler_metadata [Value])
           (make_handler_metadata [Value]) (Apply_cont (ret_ac r x))
           (Apply_cont (ret_ac r x)) [] [] [] [] [] [] [] []
           (params_rel2_plain M dead [] x Value [] [] Hx
              (params_rel2_nil M dead))
           (transport_refl [Psh_plain] [Value]) eq_refl eq_refl eq_refl
           Huc (env_rel2_empty M dead)
           (conts_rel_nil M dead CS NR RCH OV REM)
           (uc_handlers_nil M dead CS NR RCH OV REM [])
           (sks_follow2_nil [Psh_plain] [])).
Qed.

(* The statement from the fragment of
   FlambdaReaperUnboxingRefinesNeverSpec.v with the flow of the first
   rebuilt unit, with the tables of the first rebuilt unit closed and
   reading only fields with a use, as rules. *)
Lemma ret_tables_core (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr
    (flow_reach2
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    [] [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed (first_rebuild flag u e T cannot_change pdc) = true ->
  code_closed
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e)
  = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u)
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  program_refines (first_rebuild flag u e T cannot_change pdc)
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses Hret Hcheck Hcode1
    Hcode2 Hwk.
  unfold first_rebuild in *.
  set (e1 := rebuild_unit_cc_from_tables (traverse_unit flag u e) T
               cannot_change (unit_code_deps flag u e) pdc e) in *.
  set (F1 := traverse_unit flag u e1) in *.
  set (r := unit_return u) in *.
  destruct (ret_uc flag is_local u e T cannot_change dominated to_unbox pdc
              nr _ _ _ Hslots Hfrag Hclosed Hn Huses Hcheck)
    as (dead & CS & NR & _ & Hdistinct & Huc).
  fold r in Huc.
  assert (Hext : env_ext r empty_unbox_env (ret_unbox_env r)).
  { split; [ reflexivity | split; [ reflexivity | ] ].
    intros k. cbn [ret_unbox_env ue_decisions empty_unbox_env].
    rewrite lookup_cons. destruct (Pos.eqb k r) eqn:Hk.
    - right. apply Pos.eqb_eq in Hk. split; [ exact Hk | ].
      split; reflexivity.
    - left. reflexivity. }
  rewrite (proj1 (rebuild_u_ext _ _ _ _ _ _ _ _ _ _ _ r) e _ _ Hext Hret)
    in Huc.
  set (RCH := fun b f id => flow_reach2 F1 T1 b f id = true) in *.
  set (OV := fun id => over_reach F1 T1 id = true) in *.
  set (REM := fun id => rem_reach F1 T1 id = true) in *.
  (* The run of the first rebuilt unit on its own, as in
     FlambdaReaperUnboxingRefinesReach3Proofs.v. *)
  assert (Hfl0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s ->
            FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok RCH s).
  { intros n s Hrun ap f v id slots0 _ _ Hf.
    destruct (run_flows_called2 flag is_local u e1 T1 n Hslots Hfrag1 Hc1
                Hlr1)
      as (located & cds & Hcds & Hnd & Hflows).
    fold F1 in Hcds, Hflows. unfold alone in Hrun. rewrite Hrun in Hflows.
    destruct Hflows as ((Hvars & _ & Hst & _) & Hchains & Hpa).
    assert (Hclosure :
      ∀ (v0 : value) (id0 : code_id) (slots1 : list (value_slot * value)),
        lookup f (state_vars s) = Some v0 ->
        closure_of (state_statics s) v0 = Some (id0, slots1) ->
        flow_reach F1 T1 f id0 = true)
      by (intros v0 id0 slots1 Hf0 Hclo0;
          exact (closure_reach F1 T1 cds (unit_kept e1) located
                   (state_vars s) (state_statics s) f v0 id0 slots1 Hcds
                   Hvars Hst Hf0 Hclo0)).
    split; intros Hclo; unfold RCH; cbn [flow_reach2].
    + exact (Hclosure v id slots0 Hf Hclo).
    + destruct v as [c | code vs0 | slot decls vs | sym | tag fields
                     | elements | contents | l | cl applied aa];
        try (unfold flow_reach_u; rewrite (Hclosure _ id slots0 Hf Hclo);
             reflexivity).
      exact (partial_reach is_local F1 T1 cds (unit_kept e1) located
               (state_statics s) f cl applied aa id slots0 Hc1 Hcds Hnd Hst
               Hchains (Hpa f _ Hf) (Hvars f _ Hf) Hclo). }
  assert (Hov0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_over_ok OV s).
  { intros n s Hrun.
    pose proof (run_over_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hover.
    fold F1 in Hover. unfold alone in Hrun. rewrite Hrun in Hover.
    exact (step_over_ok_mono _ _ s (over_used_reach F1 T1) Hover). }
  assert (Hrm0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_rem_ok REM s).
  { intros n s Hrun.
    pose proof (run_rem_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hrem.
    fold F1 in Hrem. unfold alone in Hrun. rewrite Hrun in Hrem.
    exact (step_rem_ok_mono _ _ s (rem_used_reach F1 T1) Hrem). }
  destruct (exists_plain2
              (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                      to_unbox e)) dead)
    as (x & Hx).
  assert (Hfl : flow_run RCH (under r x e1)).
  { refine (run_pred_under r x _ e1 Hcode1 (state_under_flow_ok r x RCH) _
              Hfl0).
    intros s1 Hs1 _ ap f v id slots0 Hap. rewrite Hs1 in Hap.
    discriminate Hap. }
  assert (Hov : over_run OV (under r x e1)).
  { refine (run_pred_under r x _ e1 Hcode1 (state_under_over_ok r x OV) _
              Hov0).
    intros s1 Hs1 Hc. unfold step_over_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hrm : rem_run REM (under r x e1)).
  { refine (run_pred_under r x _ e1 Hcode1 (state_under_rem_ok r x REM) _
              Hrm0).
    intros s1 Hs1 Hc. unfold step_rem_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hpa : conts_values_all
                  (FlambdaReaperPartialGroupsProofs.pa_ok empty_static_env)
                  (ret_base r x)).
  { cbn. split; [ split; [ constructor | exact I ] | exact I ]. }
  assert (He2 :
    rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
      (unit_code_deps flag u e) dominated to_unbox pdc e
    = rebuild_expr_u true (traverse_unit flag u e) (solution_of_tables T)
        (fun n => mem_node n cannot_change) (unit_code_deps flag u e) pdc
        (static_names code_ids_bound e) (bound_code_metadata e)
        (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        (snd (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        [] None empty_unbox_env e).
  { unfold rebuild_unit_unbox_fixed, rebuild_unit_unbox_repr_fixed,
      rebuild_unit_unbox_repr_mode.
    destruct (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e).
    reflexivity. }
  rewrite He2.
  refine (refines_of_under r x e1 _ Hcode1 _ _
            (uc_refines_base _ Hdistinct dead CS NR RCH OV REM _ _ e1 _ Huc
               (ret_conts_rel _ dead CS NR RCH OV REM r x Hx) Hpa Hfl Hov
               Hrm)).
  - rewrite <- He2. exact Hcode2.
  - intros n vs hp rd Hrun.
    destruct (well_kinded_unit_exits slots r (unit_exn u) e1 n r vs hp rd Hwk
                Hrun)
      as (_ & v & Hv & Hk).
    exists v. split; [ exact Hv | exact Hk ].
Qed.

(* The statement, with the tables of the first rebuilt unit closed and
   reading only fields with a use, as rules. *)
Lemma ret_tables_flow3_refines_cc (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  used_reach_covered (traverse_unit flag u e) T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1 e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed (first_rebuild flag u e T cannot_change pdc) = true ->
  code_closed
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e)
  = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u)
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  program_refines (first_rebuild flag u e T cannot_change pdc)
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Hcov Hcheck Hcode1
    Hcode2 Hwk.
  unfold calls_unboxing_unit_flow3_ret_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  destruct (covered_parts _ _ _ _ e Hcov) as (Hr & Ho & Hm).
  pose proof (proj1 (calls_mono_f3 _ _ _ _ _ _ _ nr _ _ _ _ _ _ _ Hr Ho Hm)
                e _ _ (incl_refl _) Hcalls) as Hcalls1.
  pose proof (proj1 (calls_in_never _ _ _ _ _ _ _ _ _ _ _) e _ _ Hcalls1)
    as Hn.
  exact (ret_tables_core flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses
           Hret Hcheck Hcode1 Hcode2 Hwk).
Qed.

(* The same for the fragment of FlambdaReaperUnboxingRefinesNeverSpec.v. *)
Lemma ret_tables_never_refines_cc (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_unboxing_unit_never_ret_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  used_reach_covered (traverse_unit flag u e) T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1 e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed (first_rebuild flag u e T cannot_change pdc) = true ->
  code_closed
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e)
  = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u)
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  program_refines (first_rebuild flag u e T cannot_change pdc)
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Hcov Hcheck Hcode1
    Hcode2 Hwk.
  unfold calls_unboxing_unit_never_ret_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  destruct (covered_parts _ _ _ _ e Hcov) as (Hr & Ho & Hm).
  pose proof (proj1 (calls_mono_n _ _ _ _ _ _ _ nr _ _ _ _ _ _ _ Hr Ho Hm)
                e _ _ (incl_refl _) Hcalls) as Hn.
  exact (ret_tables_core flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses
           Hret Hcheck Hcode1 Hcode2 Hwk).
Qed.

Theorem rebuild_unbox_unit_flow3_ret_refines_cc :
  rebuild_unbox_unit_flow3_ret_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox pdc nr slots
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck Hcode1
    Hcode2 Hwk.
  exact (ret_tables_flow3_refines_cc flag is_local u e T T1 cannot_change
           dominated to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1
           (check_closed_sound is_local _ _ Hclosed1)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs1)
           Hcalls Hcov Hcheck Hcode1 Hcode2 Hwk).
Qed.

Theorem rebuild_unbox_unit_flow3_ret_refines_observably :
  rebuild_unbox_unit_flow3_ret_refines_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox pdc nr slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck Hcode1 Hcode2 Hwk.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed
              (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                 is_local u e T Hslots Hproj)
              Hexact Hccc Hwid)
           (rebuild_unbox_unit_flow3_ret_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox pdc nr slots Hslots Hfrag
              Hclosed Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck Hcode1 Hcode2
              Hwk)).
Qed.

(* ======================================================================== *)
(* The class                                                                *)
(* ======================================================================== *)

Theorem cc_positions_flow3_ret_refines_observably :
  cc_positions_flow3_ret_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hcode1 Hcode2 Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (FlambdaReaperUnboxingRefinesWithin15Proofs.cc_positions_within
                flag is_local u e T cannot_change pdc r HL Ha Hp Hw)
    as Hpos.
  destruct (FlambdaReaperUnboxingRefinesWithin14Proofs.positions_closed
              is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (ret_tables_flow3_refines_cc flag is_local u e T _ cannot_change
              dominated to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1
              Hlr1 Hcalls
              (FlambdaReaperUnboxingRefinesWithin14Proofs
               .positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
              Hcheck Hcode1 Hcode2 Hwk)).
Qed.

Theorem cc_positions_auto_ret_refines_observably :
  cc_positions_auto_ret_refines_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Hw Hcalls Hcheck Hcode1 Hcode2 Hwk.
  exact (cc_positions_flow3_ret_refines_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r slots Hslots Hproj Hfrag
           Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HL
           (FlambdaReaperUnboxingRefinesWithin15Proofs
            .traverse_arguments_called (fun _ => false) u e T (proj1 HL))
           (FlambdaReaperUnboxingRefinesWithin15Proofs
            .traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj1 HL))
           Hw Hcalls Hcheck Hcode1 Hcode2 Hwk).
Qed.

Theorem cc_positions_never_ret_refines_observably :
  cc_positions_never_ret_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hcode1 Hcode2 Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (FlambdaReaperUnboxingRefinesWithin15Proofs.cc_positions_within
                flag is_local u e T cannot_change pdc r HL Ha Hp Hw)
    as Hpos.
  destruct (FlambdaReaperUnboxingRefinesWithin14Proofs.positions_closed
              is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (ret_tables_never_refines_cc flag is_local u e T _ cannot_change
              dominated to_unbox pdc _ slots Hslots Hfrag Hclosed Hfrag1 Hc1
              Hlr1 Hcalls
              (FlambdaReaperUnboxingRefinesWithin14Proofs
               .positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
              Hcheck Hcode1 Hcode2 Hwk)).
Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End UE.

Theorem ret_examples : ret_examples_statement.
Proof.
  unfold ret_examples_statement.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  - change (RetExamples.facts CcTrailingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
    refine (rebuild_unbox_unit_flow3_ret_refines_observably Auto
              (fun _ => false) UE.interface CcTrailingExample.unit_expr
              (RetExamples.tables CcTrailingExample.unit_expr)
              (RetExamples.tables1 CcTrailingExample.unit_expr) [] [] [] true
              (fun _ => false) [] _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
  - change (RetExamples.facts CcLeadingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcLeadingExample.unit_expr).
    refine (rebuild_unbox_unit_flow3_ret_refines_observably Auto
              (fun _ => false) UE.interface CcLeadingExample.unit_expr
              (RetExamples.tables CcLeadingExample.unit_expr)
              (RetExamples.tables1 CcLeadingExample.unit_expr) [] [] [] true
              (fun _ => false) [] _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
Qed.

Theorem ret_positions_examples : ret_positions_examples_statement.
Proof.
  unfold ret_positions_examples_statement.
  assert (HT : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcTrailingExample.unit_expr)
                 (RetExamples.tables CcTrailingExample.unit_expr))
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  assert (HL : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcLeadingExample.unit_expr)
                 (RetExamples.tables CcLeadingExample.unit_expr))
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  split; [ exact HT | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact HL | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  - change (RetExamples.facts CcTrailingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
    refine (cc_positions_auto_ret_refines_observably (fun _ => false)
              UE.interface CcTrailingExample.unit_expr
              (RetExamples.tables CcTrailingExample.unit_expr) [] [] [] true
              (fun _ => false) CcTrailingExample.shift []
              _ _ _ _ _ _ _ _ _ _ _ _ _ HT _ _ _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
  - change (RetExamples.facts CcLeadingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcLeadingExample.unit_expr).
    refine (cc_positions_auto_ret_refines_observably (fun _ => false)
              UE.interface CcLeadingExample.unit_expr
              (RetExamples.tables CcLeadingExample.unit_expr) [] [] [] true
              (fun _ => false) CcLeadingPositions.r []
              _ _ _ _ _ _ _ _ _ _ _ _ _ HL _ _ _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
Qed.
