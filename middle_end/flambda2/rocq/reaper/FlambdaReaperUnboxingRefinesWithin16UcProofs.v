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

(* The relation of the two rebuilds of
   FlambdaReaperUnboxingRefinesCallsProofs.v
   ([rebuild_unbox_modes_uc_gen]), built with the return continuation of
   the unit described as a continuation of one parameter kept with a use
   (FlambdaReaperUnboxingRefinesWithin16Spec.v): the walk of the fragment
   starts from that description, the environment of the first rebuild
   from none (the return continuation of the unit keeps every parameter,
   [ci_mask]), and that of the second from the decision [Keep Value]
   ([ret_unbox_env]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaRenameApartSpec FlambdaKindModel
  FlambdaModel FlambdaPrimitiveModel FlambdaBindersSpec FlambdaWellFormedSpec
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec
  FlambdaPrimitiveSpec FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperFlowSpec FlambdaReaperRebuildSpec FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesOverSpec
  FlambdaReaperUnboxingRefinesOver1Spec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesNever2Spec
  FlambdaReaperUnboxingRefinesCallsProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaNameAbstractionSpec
  FlambdaReaperPartialGroupsProofs.
Import ListNotations.

(* The decisions of the second rebuild with the return continuation [r] of
   the unit described: one parameter kept. *)
Definition ret_unbox_env (r : continuation) : unbox_env :=
  {| ue_env := empty_env; ue_decisions := [(r, [Decided (Keep Value)])];
     ue_drop_projections := false |}.

(* [rebuild_unbox_modes_uc_gen] without types and with the heap primitives
   of [in_flow_fragment], from the continuations [C0] that describe the
   return continuation [r] of the unit. *)
Lemma ret_uc (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (reach : bool -> variable -> code_id -> bool)
    (ovr rem : code_id -> bool) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr reach ovr rem [] [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  ∃ (dead : list variable) (CS : code_id -> option code_shape)
    (NR : code_id -> bool),
    (∀ z : variable,
       among z dead = true ->
       s_has_usage (solution_of_tables T) (Node_variable z) = false)
    ∧ distinct
        (field_variables
           (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                   to_unbox e)))
      = true
    ∧ uc (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                 to_unbox e))
        dead CS NR (fun b f id => reach b f id = true)
        (fun id => ovr id = true) (fun id => rem id = true)
        [(unit_return u, Kshape [Psh_plain] [Value] true)]
        (rebuild_unit_cc_with None (traverse_unit flag u e)
           (solution_of_tables T) (fun n => mem_node n cannot_change)
           (unit_code_deps flag u e) pdc e)
        (rebuild_expr_u true (traverse_unit flag u e) (solution_of_tables T)
           (fun n => mem_node n cannot_change) (unit_code_deps flag u e) pdc
           (static_names code_ids_bound e) (bound_code_metadata e)
           (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                   to_unbox e))
           (snd (unit_unboxed_fields (traverse_unit flag u e) T dominated
                   to_unbox e))
           [] None (ret_unbox_env (unit_return u)) e).
Proof.
  intros Hslots Hfragment Hclosed Hcalls Huses Hcheck.
  set (types := @None subkinds_types).
  assert (Hunused : ∀ t : subkinds_types, types = Some t ->
            ∀ (n : node) (ps : param_subkind) (S : static_env) (v : value),
              s_has_usage (solution_of_tables T) n = false ->
              value_at S (st_rewrite t n ps) v = true)
    by (intros t Ht; discriminate Ht).
  assert (Htabled : ∀ t : subkinds_types, types = Some t ->
            ∀ (k : continuation) (params : list (node * param_subkind)),
              (k, params) ∈ handlers_params e ->
              lookup k (st_conts t) = Some params)
    by (intros t Ht; discriminate Ht).
  set (F := traverse_unit flag u e) in *.
  pose proof (unit_unboxed_fields_fresh F T dominated to_unbox e)
    as [Hdistinct Hfresh].
  pose proof (unboxed_fields_of_names_fresh F T (bound_code_my_closures e)
                dominated to_unbox
                (FlambdaNameAbstractionSpec.fresh_name (names_of e)))
    as Hnext.
  cbv zeta in Hnext. destruct Hnext as (Hnext & _ & _).
  unfold rebuild_unit_cc_with.
  destruct (unit_unboxed_fields F T dominated to_unbox e) as [unboxed next]
    eqn:Hunboxed.
  cbn [fst snd] in Hcalls, Huses, Hdistinct, Hfresh |- *.
  assert (Hnext' : (FlambdaNameAbstractionSpec.fresh_name (names_of e)
                    <= next)%positive).
  { unfold unit_unboxed_fields in Hunboxed. rewrite Hunboxed in Hnext.
    exact Hnext. }
  clear Hnext.
  pose proof (check_closed_sound is_local F T Hclosed) as Hcl.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts_gen flag u e True
              false Hfragment (or_introl I))
    as (noted & deps & cds & Hedges & _).
  assert (Hfields_read :
    ∀ (x : variable) (fields : unboxed_fields) (f : field)
      (v : unboxed_field),
      fields_of unboxed x = Some fields -> (f, v) ∈ fields ->
      ∃ w base : node,
        g_accessor (graph_of_facts F) w f base
        ∧ s_usages (solution_of_tables T) (Node_variable x) base = true
        ∧ s_has_usage (solution_of_tables T) w = true).
  { intros x fields f v Hx Hin. apply (fields_of_in unboxed) in Hx.
    pose proof Hx as Hxu.
    unfold unit_unboxed_fields in Hunboxed.
    assert (Hx' : (Node_variable x, fields)
                  ∈ fst (unboxed_fields_of_names F T (bound_code_my_closures e)
                           dominated to_unbox
                           (FlambdaNameAbstractionSpec.fresh_name
                              (names_of e))))
      by (rewrite Hunboxed; exact Hx).
    destruct (unboxed_fields_of_names_in F T _ dominated to_unbox _ _ _ Hx')
      as (a & next' & ->).
    destruct (mk_unboxed_fields_in F T _ dominated to_unbox _ a _ next' f _
                Hin)
      as (use & Huse).
    destruct (get_fields_in F T _ f use Huse)
      as (w & base & Hacc & Hbase & Hw).
    rewrite (add_usages_unboxed F T _ unboxed _ _ true Huses Hxu) in Hbase.
    apply mem_node_In in Hbase.
    destruct (get_direct_usages_in T _ _ Hbase) as [Hus _].
    exists w, base. split; [ exact Hacc | split; [ exact Hus | ] ].
    destruct Hw as [Hw | Hw]; [ | exact Hw ].
    exact (has_usage_any _ _ _ Hcl _ Hw). }
  assert (Hreads_found :
    ∀ (x y : variable) (kind : flambda_kind) (f : field)
      (fields : unboxed_fields),
      fields_of unboxed x = None -> fields_of unboxed y = Some fields ->
      g_accessor (graph_of_facts F) (Node_variable x) f (Node_variable y) ->
      is_block_like_field f = true ->
      is_dead_var (solution_of_tables T) x kind = false ->
      is_var_used (solution_of_tables T) x kind = true ->
      kind = Value ∨ (∃ nk : naked_number_kind, kind = Naked_number nk) ->
      ∃ v : variable,
        Keyed.lookup field_eqb f fields = Some (Not_unboxed v)).
  { intros x y kind f fields Hx Hy Hacc Hblock Hdead Hused Hkind.
    assert (Hsx : mem_node (Node_variable x) (t_has_source T) = true).
    { unfold is_dead_var in Hdead.
      destruct Hkind as [-> | (nk & ->)]; simpl in Hdead;
        apply negb_false_iff in Hdead; exact Hdead. }
    assert (Hux : mem_node (Node_variable x) (t_has_usage T) = true).
    { unfold is_var_used in Hused.
      destruct Hkind as [-> | (nk & ->)]; exact Hused. }
    unfold unit_unboxed_fields in Hunboxed.
    assert (Hhx : has_to_be_unboxed dominated to_unbox (Node_variable x)
                  = false).
    { destruct (has_to_be_unboxed dominated to_unbox (Node_variable x))
        eqn:Hh; [ | reflexivity ].
      unfold has_to_be_unboxed in Hh.
      apply existsb_exists in Hh as ([a x'] & Hin & Htest).
      apply andb_true_iff in Htest as [Hx' Ha].
      apply node_eqb_eq in Hx'. subst x'.
      pose proof (unboxed_fields_of_names_bound F T
                    (bound_code_my_closures e) dominated to_unbox
                    (FlambdaNameAbstractionSpec.fresh_name (names_of e)) a
                    (Node_variable x) Hin Ha)
        as Hb.
      rewrite Hunboxed in Hb. cbn [fst] in Hb. unfold fields_of in Hx.
      exfalso.
      exact (keyed_lookup_none_not_in node_eqb node_eqb_decides _ _ Hx Hb). }
    apply (fields_of_in unboxed) in Hy.
    assert (Hy' : (Node_variable y, fields)
                  ∈ fst (unboxed_fields_of_names F T
                           (bound_code_my_closures e) dominated to_unbox
                           (FlambdaNameAbstractionSpec.fresh_name
                              (names_of e))))
      by (rewrite Hunboxed; exact Hy).
    destruct (unboxed_fields_of_names_dom F T _ dominated to_unbox _ _ _ Hy')
      as (a & next' & Hdom & Ha & Hfields).
    unfold check_unboxed_reads in Hcheck. rewrite forallb_forall in Hcheck.
    specialize (Hcheck _ Hacc). cbn beta iota in Hcheck.
    rewrite Hsx, Hux, Hhx in Hcheck. simpl in Hcheck.
    rewrite forallb_forall in Hcheck. specialize (Hcheck _ Hdom).
    cbn beta iota in Hcheck. rewrite node_eqb_refl, Ha in Hcheck.
    simpl in Hcheck. apply andb_true_iff in Hcheck as [Hnau Hsrc].
    apply negb_true_iff in Hnau.
    assert (Hfs : is_function_slot f = false)
      by (destruct f; try discriminate Hblock; reflexivity).
    assert (Hdata : is_data_field f = true)
      by (destruct f; try discriminate Hblock; reflexivity).
    assert (Hus : mem_pair (Node_variable y) (Node_variable y) (t_usages T)
                  = true)
      by exact (usages_accessor _ _ _ Hcl _ _ _ Hacc Hnau).
    assert (Hhu : mem_node (Node_variable y) (t_has_usage T) = true)
      by exact (has_usage_accessor _ _ _ Hcl _ _ _ Hux Hacc).
    assert (Huses' : mem_node (Node_variable y)
                       (add_usages_through_function_slots F T
                          (bound_code_my_closures e) true
                          (get_direct_usages T [Node_variable y]))
                     = true).
    { rewrite (add_usages_unboxed F T _ unboxed _ _ true Huses Hy).
      apply mem_node_In. apply get_direct_usages_self; assumption. }
    subst fields.
    destruct (get_fields_found F T _ _ _ _ Hacc Huses' Hfs Hux)
      as [Hex Hall].
    apply (mk_unboxed_fields_lookup F T _ dominated to_unbox _ a f Hdata).
    - intros Hno. rewrite Hno in Hsrc. discriminate Hsrc.
    - exact Hex.
    - intros use Hin.
      destruct (Hall use Hin) as [-> | (flow_to & -> & Hw)];
        [ left; reflexivity | right ].
      exists flow_to. split; [ reflexivity | ].
      destruct (forallb _ flow_to) eqn:Hft; [ | reflexivity ].
      rewrite forallb_forall in Hft. rewrite (Hft _ Hw) in Hhx.
      discriminate Hhx. }
  set (dead := filter (fun z =>
                         negb (s_has_usage (solution_of_tables T)
                                 (Node_variable z))
                         && is_none (fields_of unboxed z))
                 (variables_of e)).
  assert (Hdead : ∀ z, among z dead = true ->
            s_has_usage (solution_of_tables T) (Node_variable z) = false).
  { intros z Hz. apply among_In in Hz. unfold dead in Hz.
    apply filter_In in Hz as [_ Hz]. apply andb_true_iff in Hz as [Hz _].
    apply negb_true_iff in Hz. exact Hz. }
  destruct (proj1 (rebuild_uc_h F (solution_of_tables T)
                     (fun n => mem_node n cannot_change)
                     (unit_code_deps flag u e) pdc
                     (static_names code_ids_bound e) (bound_code_metadata e)
                     unboxed
                     (FlambdaNameAbstractionSpec.fresh_name (names_of e))
                     next dead noted deps cds (unit_kept e) (unit_codes e)
                     (static_names symbols_of_binding e) is_local nr reach
                     ovr rem types Hcl Hslots
                     Hfields_read Hreads_found Hdead Hunused False)
              e empty_env (ret_unbox_env (unit_return u))
              [(unit_return u, (exn_pdescs, true))] None (unit_conts u))
    as (Huc & _).
  - split.
    + intros k ps h Hl. rewrite lookup_cons in Hl.
      destruct (Pos.eqb k (unit_return u)); [ | discriminate Hl ].
      injection Hl as <- _. reflexivity.
    + reflexivity.
    + intros x. reflexivity.
    + reflexivity.
    + reflexivity.
    + reflexivity.
    + intros k. cbn [ret_unbox_env ue_decisions]. rewrite !lookup_cons.
      destruct (Pos.eqb k (unit_return u)); reflexivity.
    + intros k. rewrite lookup_cons.
      destruct (Pos.eqb k (unit_return u)) eqn:Hk; [ right | left ].
      * split; [ reflexivity | ]. exists exn_pdescs, true.
        split; reflexivity.
      * reflexivity.
    + intros k ps h _. left. reflexivity.
  - exact Hcalls.
  - split; [ | split ].
    + intros z Hz. split; [ exact (Hfresh z Hz) | ].
      intros Hu Hn. apply among_In. unfold dead. apply filter_In.
      split; [ exact Hz | ]. rewrite Hu, Hn. reflexivity.
    + intros k Hk.
      assert (Hle : (k <= fold_right Pos.max 1 (names_of e))%positive)
        by (apply fold_max_le; unfold names_of; apply in_or_app; right;
            exact Hk).
      unfold FlambdaNameAbstractionSpec.fresh_name in Hnext' |- *.
      split; intros ->; lia.
    + exact Htabled.
  - exact Hedges.
  - exists dead. do 2 eexists.
    split; [ exact Hdead | split; [ exact Hdistinct | ] ].
    exact Huc.
Qed.
