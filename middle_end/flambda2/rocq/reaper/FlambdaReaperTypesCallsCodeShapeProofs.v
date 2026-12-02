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

(* The shapes of the code of the unit in the relation of the two rebuilds
   across calls (FlambdaReaperUnboxingRefinesCallsSimProofs.uc), for
   FlambdaReaperTypesCallsShapesProofs.v. This file needs no review.

   [rebuild_unbox_modes_uc_csf] is
   FlambdaReaperUnboxingRefinesCallsProofs.rebuild_unbox_modes_uc_gen with
   the shapes of the code named: those of
   FlambdaReaperUnboxingRefinesCallsProofs.CSf, read off the decisions of
   the code ([code_pdescs]), and the code that never returns [NRf nr].
   [csf_results] reads the shapes of the results off those decisions:
   [cs_results] is [flat_map pshape_of] of the descriptions of the results
   of the code, and the description of the result of rank [i], of the node
   [r] of the code dep, is not [Keep_unused] where [r] has a use, and is
   [Unbox] of the fields of [r] where the unboxing gives [r] fields. So a
   result with a use is not [Psh_dead] in [cs_results] (when the change of
   calling conventions keeps it, [pd_keep]), and an unboxed result is
   [Psh_unboxed] of its fields.

   The returns of code in the fragment of
   FlambdaReaperUnboxingRefinesCallsSpec.v ([calls_expr]): the code that a
   term of the fragment binds is of it ([calls_expr_codes]); at a return
   of a term to a continuation that it does not bind again, the arguments
   meet the descriptions of the continuation ([calls_expr_returns],
   [args_ok2]), so that an unboxed argument has a description
   ([args_ok2_unboxed]); and the descriptions of the results of code are
   [result_decision_ok] at their nodes ([code_pdescs_results]). *)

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
  FlambdaReaperPartialGroupsProofs FlambdaTermInductionProofs.
From OxCamlFlambda2 Require Import FlambdaReaperDeadFramesSpec.
Import ListNotations.

(* ======================================================================== *)
(* The relation with the shapes of the code named                          *)
(* ======================================================================== *)

Lemma rebuild_unbox_modes_uc_csf (hb : bool)
    (types : subkinds_rewriting)
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (reach : bool -> variable -> code_id -> bool)
    (ovr rem : code_id -> bool) :
  (∀ t : subkinds_types, types = Some t ->
   ∀ (n : node) (ps : param_subkind) (S : static_env) (v : value),
     s_has_usage (solution_of_tables T) n = false ->
     value_at S (st_rewrite t n ps) v = true) ->
  conts_table_ok types e ->
  is_local_slots_only is_local ->
  flow_fragment hb (unit_codes e) (static_names symbols_of_binding e) e
  && distinct (static_names code_ids_of_binding e) = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  calls_unboxing_reach_never_nr nr (traverse_unit flag u e) T cannot_change
    (unit_code_deps flag u e) dominated to_unbox reach ovr rem e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  ∃ dead : list variable,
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
        dead
        (CSf (solution_of_tables T) (fun n => mem_node n cannot_change)
           (unit_code_deps flag u e) (static_names code_ids_bound e)
           (bound_code_metadata e)
           (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                   to_unbox e)))
        (NRf nr) (fun b f id => reach b f id = true)
        (fun id => ovr id = true) (fun id => rem id = true) []
        (rebuild_unit_cc_with types (traverse_unit flag u e)
           (solution_of_tables T) (fun n => mem_node n cannot_change)
           (unit_code_deps flag u e) pdc e)
        (rebuild_unit_unbox_repr_mode_with types true (fun _ => false)
           (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
           dominated to_unbox [] pdc e).
Proof.
  intros Hunused Htable Hslots Hfragment Hclosed Hcalls Hcheck.
  assert (Htabled : ∀ t : subkinds_types, types = Some t ->
            ∀ (k : continuation) (params : list (node * param_subkind)),
              (k, params) ∈ handlers_params e ->
              lookup k (st_conts t) = Some params).
  { intros t Ht k params Hin. destruct (Htable t Ht) as [Hc Hd].
    rewrite Hc.
    exact (FlambdaReaperFlowProofs.lookup_nodup_in _ _ _
             (conts_table_nodup e Hd) Hin). }
  set (F := traverse_unit flag u e) in *.
  unfold calls_unboxing_reach_never_nr in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  pose proof (unit_unboxed_fields_fresh F T dominated to_unbox e)
    as [Hdistinct Hfresh].
  pose proof (unboxed_fields_of_names_fresh F T (bound_code_my_closures e)
                dominated to_unbox
                (FlambdaNameAbstractionSpec.fresh_name (names_of e)))
    as Hnext.
  cbv zeta in Hnext. destruct Hnext as (Hnext & _ & _).
  unfold rebuild_unit_unbox_repr_mode_with, rebuild_unit_cc_with.
  destruct (unit_unboxed_fields F T dominated to_unbox e) as [unboxed next]
    eqn:Hunboxed.
  cbn [fst] in Hcalls, Huses, Hdistinct, Hfresh.
  assert (Hnext' : (FlambdaNameAbstractionSpec.fresh_name (names_of e)
                    <= next)%positive).
  { unfold unit_unboxed_fields in Hunboxed. rewrite Hunboxed in Hnext.
    exact Hnext. }
  clear Hnext.
  assert (Hchanged :
    unit_changed_representations (fun _ => false) F T dominated to_unbox [] e
    = []) by reflexivity.
  rewrite Hchanged.
  pose proof (check_closed_sound is_local F T Hclosed) as Hcl.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts_gen flag u e True hb
              Hfragment (or_introl I))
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
                     Hfields_read Hreads_found Hdead Hunused
                     (if hb then True else False))
              e empty_env empty_unbox_env [] None (unit_conts u))
    as (Huc & _).
  - split.
    + intros k ps h Hl. discriminate Hl.
    + reflexivity.
    + intros x. reflexivity.
    + reflexivity.
    + reflexivity.
    + reflexivity.
    + intros k. reflexivity.
    + intros k. left. reflexivity.
    + intros k ps h Hl. discriminate Hl.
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
  - exists dead.
    split; [ exact Hdead | split; [ exact Hdistinct | exact Huc ] ].
Qed.


(* ======================================================================== *)
(* The shapes of the results of the code                                    *)
(* ======================================================================== *)

Lemma nth_pdescs_of (ds : list decision) (keeps : list bool)
    (kinds : list flambda_kind) (i : nat) (p : pdesc) :
  nth_error (pdescs_of ds keeps kinds) i = Some p ->
  nth_error ds i = Some (pd_decision p).
Proof.
  revert ds keeps kinds. induction i as [ | i IH];
    intros [ | d ds] [ | keep keeps] [ | kind kinds] H; cbn in H;
    try discriminate H.
  - injection H as <-. reflexivity.
  - exact (IH ds keeps kinds H).
Qed.

Lemma nth_map_combine {A B C : Type} (f : A * B -> C) (l : list A)
    (l' : list B) (i : nat) (c : C) :
  nth_error (map f (combine l l')) i = Some c ->
  ∃ (a : A) (b : B),
    nth_error l i = Some a ∧ nth_error l' i = Some b ∧ c = f (a, b).
Proof.
  revert l l'. induction i as [ | i IH];
    intros [ | a l] [ | b l'] H; cbn in H; try discriminate H.
  - injection H as <-. exists a, b. split; [ reflexivity | split; reflexivity ].
  - exact (IH l l' H).
Qed.

(* The decision of a result of the code: not [Keep_unused] where the node
   has a use, [Unbox] of the fields of the node where it is unboxed. *)
Definition result_decision_ok (sol : solution)
    (unboxed : list (node * unboxed_fields)) (r : node) (d : decision)
    : Prop :=
  (s_has_usage sol r = true -> ∀ kind : flambda_kind, d <> Keep_unused kind)
  ∧ ∀ fields : unboxed_fields,
      Keyed.lookup node_eqb r unboxed = Some fields -> d = Unbox fields.

Lemma decisions_u_ok (sol : solution) (unboxed : list (node * unboxed_fields))
    (nodes : list node) (kinds : list flambda_kind) (i : nat) (r : node)
    (d : decision) :
  nth_error nodes i = Some r ->
  nth_error (decisions_u sol unboxed nodes kinds) i = Some d ->
  result_decision_ok sol unboxed r d.
Proof.
  intros Hr Hd. unfold decisions_u in Hd.
  destruct (nth_map_combine _ _ _ _ _ Hd) as (n & kind & Hn & _ & ->).
  rewrite Hr in Hn. injection Hn as <-. unfold unboxed_of_node.
  split.
  - intros _ kind'. destruct (Keyed.lookup node_eqb r unboxed);
      discriminate.
  - intros fields ->. reflexivity.
Qed.

Lemma fixed_arity_decisions_ok (sol : solution)
    (unboxed : list (node * unboxed_fields)) (nodes : list node)
    (kinds : list flambda_kind) (i : nat) (r : node) (d : decision) :
  nth_error nodes i = Some r ->
  nth_error (fixed_arity_decisions sol unboxed nodes kinds) i = Some d ->
  result_decision_ok sol unboxed r d.
Proof.
  intros Hr Hd. unfold fixed_arity_decisions in Hd.
  destruct (nth_map_combine _ _ _ _ _ Hd) as (n & kind & Hn & _ & ->).
  rewrite Hr in Hn. injection Hn as <-. unfold unboxed_of_node.
  split.
  - intros Hu kind'. destruct (Keyed.lookup node_eqb r unboxed);
      [ discriminate | ].
    unfold is_node_used. rewrite Hu.
    destruct kind; discriminate.
  - intros fields ->. reflexivity.
Qed.

(* The shapes of the results of the code [id] are those of the descriptions
   [rds] of its results, each of which is [result_decision_ok] at the node
   of the result of that rank. *)
Lemma csf_results (sol : solution) (cc : node -> bool)
    (code_deps : finite_map code_dep) (ids : list code_id)
    (codes : finite_map code_metadata)
    (unboxed : list (node * unboxed_fields)) (id : code_id)
    (cs : code_shape) :
  CSf sol cc code_deps ids codes unboxed id = Some cs ->
  ∃ (md : code_metadata) (cd : code_dep) (pds rds : list pdesc),
    lookup id codes = Some md
    ∧ lookup id code_deps = Some cd
    ∧ code_pdescs sol cc code_deps ids unboxed id md = Some (pds, rds)
    ∧ cs_results cs = flat_map pshape_of rds
    ∧ ∀ (i : nat) (r : node) (p : pdesc),
        nth_error (cd_return cd) i = Some r -> nth_error rds i = Some p ->
        result_decision_ok sol unboxed r (pd_decision p).
Proof.
  intros Hcs. unfold CSf in Hcs.
  destruct (lookup id codes) as [md | ] eqn:Hmd; [ | discriminate Hcs ].
  destruct (code_exn_decision sol code_deps unboxed id) as [d | ];
    [ | discriminate Hcs ].
  destruct (code_pdescs sol cc code_deps ids unboxed id md)
    as [[pds rds] | ] eqn:Hpd;
    [ | destruct (code_change_u _ _ _ _ _ _ _); discriminate Hcs ].
  assert (Hres : cs_results cs = flat_map pshape_of rds).
  { destruct (code_change_u sol cc code_deps ids unboxed id md);
      injection Hcs as <-; reflexivity. }
  pose proof Hpd as Hpd0. unfold code_pdescs in Hpd.
  destruct (code_change_u sol cc code_deps ids unboxed id md)
    as [ | pd rd] eqn:Hch.
  - destruct (code_calling_convention_change _ _ _ _ _ _);
      [ | discriminate Hpd ].
    destruct (lookup id code_deps) as [cd | ] eqn:Hcd; [ | discriminate Hpd ].
    destruct (cm_is_tupled md || existsb is_unbox _); [ discriminate Hpd | ].
    injection Hpd as <- <-.
    exists md, cd. do 2 eexists.
    split; [ reflexivity | split; [ first [ exact Hcd | reflexivity ] | ] ].
    split; [ exact Hpd0 | split; [ exact Hres | ] ].
    intros i r p Hr Hp.
    exact (fixed_arity_decisions_ok sol unboxed _ _ i r _ Hr
             (nth_pdescs_of _ _ _ i p Hp)).
  - destruct (code_calling_convention_change _ _ _ _ _ _);
      [ discriminate Hpd | ].
    injection Hpd as <- <-.
    unfold code_change_u in Hch.
    destruct (cannot_change_calling_convention cc ids id);
      [ discriminate Hch | ].
    destruct (lookup id code_deps) as [cd | ] eqn:Hcd; [ | discriminate Hch ].
    injection Hch as <- <-.
    exists md, cd. do 2 eexists.
    split; [ reflexivity | split; [ first [ exact Hcd | reflexivity ] | ] ].
    split; [ exact Hpd0 | split; [ exact Hres | ] ].
    intros i r p Hr Hp.
    exact (decisions_u_ok sol unboxed _ _ i r _ Hr
             (nth_pdescs_of _ _ _ i p Hp)).
Qed.

(* A result with a use, kept by the change of calling conventions, is not
   [Psh_dead]; an unboxed one is [Psh_unboxed] of its fields. *)
Lemma pshape_of_result (sol : solution)
    (unboxed : list (node * unboxed_fields)) (r : node) (p : pdesc) :
  result_decision_ok sol unboxed r (pd_decision p) ->
  (s_has_usage sol r = true ->
   ∀ kind : flambda_kind, Psh_dead kind ∉ pshape_of p)
  ∧ ∀ fields : unboxed_fields,
      Keyed.lookup node_eqb r unboxed = Some fields -> pd_keep p = true ->
      pshape_of p = [Psh_unboxed fields].
Proof.
  intros [Hu Hf]. unfold pshape_of. split.
  - intros Hhu kind. destruct (pd_keep p); [ | intros [] ].
    destruct (pd_decision p) as [d | fields | kind'] eqn:Hd;
      intros [Heq | []]; try discriminate Heq.
    injection Heq as ->. exact (Hu Hhu kind eq_refl).
  - intros fields Hl Hk. rewrite Hk, (Hf fields Hl). reflexivity.
Qed.

(* ======================================================================== *)
(* The returns of code in the fragment                                      *)
(* ======================================================================== *)

Section Returns.

Variable F : facts.
Variable sol : solution.
Variable cc : node -> bool.
Variable code_deps : finite_map code_dep.
Variable ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable nr : code_id -> bool.

(* The code that a term of the fragment binds is of the fragment. *)
Lemma calls_expr_codes (e : expr) :
  ∀ (kinds : finite_map flambda_kind) (C : finite_map (list pdesc * bool)),
    calls_expr F sol cc code_deps ids codes unboxed nr kinds C e = true ->
    ∀ (id : code_id) (c : code),
      (id, c) ∈ unit_codes e ->
      calls_code F sol cc code_deps ids codes unboxed nr id c = true.
Proof.
  induction e as [x kind d body IH | bindings body _ IH
                 | k ps md h body IHh IHb | handlers body Hhs IHb | ap | ac
                 | scrutinee arms | ]
    using FlambdaTermInductionProofs.expr_deep_ind;
    intros kinds C He id c Hin; cbn [calls_expr unit_codes] in He, Hin.
  - apply andb_true_iff in He as [_ He]. exact (IH _ _ He id c Hin).
  - apply andb_true_iff in He as [Hbs He].
    apply in_app_or in Hin as [Hin | Hin]; [ | exact (IH _ _ He id c Hin) ].
    apply in_flat_map in Hin as (b & Hb & Hin).
    destruct b as [id' c' | | ]; [ | destruct Hin | destruct Hin ].
    destruct Hin as [Heq | []]. injection Heq as <- <-.
    rewrite forallb_forall in Hbs. exact (Hbs _ Hb).
  - apply andb_true_iff in He as [Hh He].
    cbn [handler_unit_codes calls_handler] in Hin, Hh.
    apply in_app_or in Hin as [Hin | Hin]; [ | exact (IHb _ _ He id c Hin) ].
    apply andb_true_iff in Hh as [_ Hh]. exact (IHh _ _ Hh id c Hin).
  - apply andb_true_iff in He as [Hh He].
    apply in_app_or in Hin as [Hin | Hin]; [ | exact (IHb _ _ He id c Hin) ].
    apply in_flat_map in Hin as ([k [ps md h]] & Hkh & Hin).
    rewrite forallb_forall in Hh. specialize (Hh _ Hkh).
    cbn [handler_unit_codes calls_handler] in Hin, Hh.
    apply andb_true_iff in Hh as [_ Hh].
    rewrite Forall_forall in Hhs.
    exact (Hhs _ Hkh _ _ Hh id c Hin).
  - destruct Hin.
  - destruct Hin.
  - destruct Hin.
  - destruct Hin.
Qed.

(* At a return of the term to a continuation that it does not bind again,
   the arguments are as the descriptions [ps] of the continuation ask. *)
Lemma calls_expr_returns (k : continuation) (ps : list pdesc) (b : bool)
    (e : expr) :
  ∀ (kinds : finite_map flambda_kind) (C : finite_map (list pdesc * bool)),
    calls_expr F sol cc code_deps ids codes unboxed nr kinds C e = true ->
    lookup k C = Some (ps, b) ->
    ∀ ac : apply_cont,
      ac ∈ applies_to k e ->
      ∃ kinds' : finite_map flambda_kind,
        args_ok2 sol unboxed kinds' ps (ac_args ac) = true.
Proof.
  induction e as [x kind d body IH | bindings body _ IH
                 | k' params md h body IHh IHb | handlers body Hhs IHb | ap
                 | ac0 | scrutinee arms | ]
    using FlambdaTermInductionProofs.expr_deep_ind;
    intros kinds C He Hk ac Hin; cbn [calls_expr applies_to] in He, Hin.
  - apply andb_true_iff in He as [_ He]. exact (IH _ _ He Hk ac Hin).
  - apply andb_true_iff in He as [_ He]. exact (IH _ _ He Hk ac Hin).
  - apply andb_true_iff in He as [Hh He].
    cbn [handler_applies_to calls_handler] in Hin, Hh.
    apply in_app_or in Hin as [Hin | Hin].
    + apply andb_true_iff in Hh as [_ Hh]. exact (IHh _ _ Hh Hk ac Hin).
    + destruct (Pos.eqb k' k) eqn:E; [ destruct Hin | ].
      apply (IHb _ _ He); [ | exact Hin ].
      rewrite lookup_cons. rewrite (Pos.eqb_sym k k'), E. exact Hk.
  - apply andb_true_iff in He as [Hh He].
    destruct (existsb (fun '(k', _) => Pos.eqb k' k) handlers) eqn:Hex;
      [ destruct Hin | ].
    assert (Hk' : lookup k
                    (map (fun '(k0, h) =>
                            (k0, (handler_pdescs sol unboxed false h, true)))
                         handlers
                     ++ C)
                  = Some (ps, b)).
    { rewrite lookup_app.
      match goal with
      | |- match lookup k ?l with _ => _ end = _ =>
        destruct (lookup k l) eqn:E; [ | exact Hk ]
      end.
      apply lookup_in in E. apply in_map_iff in E as ([k0 h0] & Heq & Hin0).
      injection Heq as -> _. exfalso.
      assert (Htrue : existsb (fun '(k', _) => Pos.eqb k' k) handlers = true).
      { apply existsb_exists. exists (k, h0).
        split; [ exact Hin0 | apply Pos.eqb_refl ]. }
      rewrite Htrue in Hex. discriminate Hex. }
    apply in_app_or in Hin as [Hin | Hin]; [ | exact (IHb _ _ He Hk' ac Hin) ].
    apply in_flat_map in Hin as ([k0 [params md h]] & Hkh & Hin).
    rewrite forallb_forall in Hh. specialize (Hh _ Hkh).
    cbn [handler_applies_to calls_handler] in Hin, Hh.
    apply andb_true_iff in Hh as [_ Hh].
    rewrite Forall_forall in Hhs.
    exact (Hhs _ Hkh _ _ Hh Hk' ac Hin).
  - destruct Hin.
  - destruct (Pos.eqb (ac_continuation ac0) k) eqn:E; [ | destruct Hin ].
    destruct Hin as [<- | []]. apply Pos.eqb_eq in E.
    exists kinds. unfold apply_cont_ok2 in He. rewrite E, Hk in He.
    exact He.
  - apply andb_true_iff in He as [_ He].
    apply filter_In in Hin as [Hin Hkac]. apply Pos.eqb_eq in Hkac.
    apply in_map_iff in Hin as ([z ac1] & Heq & Hin). cbn [snd] in Heq.
    subst ac1.
    apply (keyed_in_compact Z.eqb Z.eqb_eq) in Hin.
    apply (keyed_lookup_in Z.eqb Z.eqb_eq) in Hin.
    rewrite forallb_forall in He. specialize (He _ Hin).
    exists kinds. unfold apply_cont_ok2 in He. rewrite Hkac, Hk in He.
    exact He.
  - destruct Hin.
Qed.

(* The argument of rank [i] of [args], unboxed, is that of a description
   that the arguments meet. *)
Lemma args_ok2_unboxed (kinds : finite_map flambda_kind) (ps : list pdesc)
    (args : list simple) (i : nat) (x : variable) (fields : unboxed_fields) :
  args_ok2 sol unboxed kinds ps args = true ->
  nth_error args i = Some (Var x) ->
  fields_of unboxed x = Some fields ->
  ∃ p : pdesc,
    nth_error ps i = Some p ∧ arg_ok sol unboxed kinds p (Var x) = true.
Proof.
  revert ps args. induction i as [ | i IH]; intros [ | p ps] [ | a args] Hok
    Ha Hx; cbn in Ha; try discriminate Ha.
  - injection Ha as ->. cbn in Hok.
    apply andb_true_iff in Hok as [Hx' _].
    unfold fields_of in Hx.
    unfold FlambdaReaperUnboxingRefinesSpec.plain_simple,
      FlambdaReaperUnboxingRefinesSpec.plain_variable, Keyed.is_bound in Hx'.
    cbv beta iota in Hx'.
    rewrite Hx in Hx'. discriminate Hx'.
  - injection Ha as ->. cbn in Hok. apply andb_true_iff in Hok as [Hp _].
    exists p. split; [ reflexivity | exact Hp ].
  - cbn in Hok. apply andb_true_iff in Hok as [_ Hok].
    rewrite forallb_forall in Hok.
    pose proof (Hok (Var x) (nth_error_In _ _ Ha)) as Hx'.
    unfold fields_of in Hx.
    unfold FlambdaReaperUnboxingRefinesSpec.plain_simple,
      FlambdaReaperUnboxingRefinesSpec.plain_variable, Keyed.is_bound in Hx'.
    cbv beta iota in Hx'.
    rewrite Hx in Hx'. discriminate Hx'.
  - cbn in Hok. apply andb_true_iff in Hok as [_ Hok].
    exact (IH ps args Hok Ha Hx).
Qed.

End Returns.

(* The descriptions of the results of code: each is [result_decision_ok]
   at the node of the result of that rank. *)
Lemma code_pdescs_results (sol : solution) (cc : node -> bool)
    (code_deps : finite_map code_dep) (ids : list code_id)
    (unboxed : list (node * unboxed_fields)) (id : code_id)
    (md : code_metadata) (pds rds : list pdesc) (cd : code_dep) :
  code_pdescs sol cc code_deps ids unboxed id md = Some (pds, rds) ->
  lookup id code_deps = Some cd ->
  ∀ (i : nat) (r : node) (p : pdesc),
    nth_error (cd_return cd) i = Some r -> nth_error rds i = Some p ->
    result_decision_ok sol unboxed r (pd_decision p).
Proof.
  intros Hpd Hcd0. unfold code_pdescs in Hpd.
  destruct (code_change_u sol cc code_deps ids unboxed id md)
    as [ | pd rd] eqn:Hch.
  - destruct (code_calling_convention_change _ _ _ _ _ _);
      [ | discriminate Hpd ].
    rewrite Hcd0 in Hpd.
    destruct (cm_is_tupled md || existsb is_unbox _); [ discriminate Hpd | ].
    injection Hpd as <- <-.
    intros i r p Hr Hp.
    exact (fixed_arity_decisions_ok sol unboxed _ _ i r _ Hr
             (nth_pdescs_of _ _ _ i p Hp)).
  - destruct (code_calling_convention_change _ _ _ _ _ _);
      [ discriminate Hpd | ].
    injection Hpd as <- <-.
    unfold code_change_u in Hch.
    destruct (cannot_change_calling_convention cc ids id);
      [ discriminate Hch | ].
    rewrite Hcd0 in Hch. injection Hch as <- <-.
    intros i r p Hr Hp.
    exact (decisions_u_ok sol unboxed _ _ i r _ Hr
             (nth_pdescs_of _ _ _ i p Hp)).
Qed.
