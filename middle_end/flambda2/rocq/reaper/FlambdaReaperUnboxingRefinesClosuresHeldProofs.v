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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresHeldSpec.v.

   With no carrier, [repr_expr_h] is [repr_expr_g] ([g_within_h]: the
   checks of carriers hold of an empty [held]), so that the fragment holds
   that of FlambdaReaperUnboxingRefinesClosuresUpSpec.v.

   The statements: the two rebuilt units of the fragment are related by
   the relation with carriers
   (FlambdaReaperUnboxingRefinesClosuresHeldSimProofs.rv), built by
   FlambdaReaperUnboxingRefinesClosuresHeldRebuildProofs.rebuild_rv at the
   dead continuations [DK] of [held_conts]; the premises of its simulation
   ([rv_refines_flow]) on the names [MH], the carriers and their shapes
   come from [repr_held_unboxing_nr] ([held_names_ok]): a carrier is a
   name of the unit, so below the first name of the wrappers, neither
   unboxed nor changed nor the variable of a field, and a continuation of
   [held_conts] is one of the unit, not live at its start
   ([rebuild_repr_held_modes_with_refines_cc], which is
   [rebuild_repr_up_modes_with_rr_names] of
   FlambdaReaperUnboxingRefinesClosuresProofs.v with [rv]). The
   statements compose it as
   FlambdaReaperUnboxingRefinesClosuresUpProofs.v composes
   [rebuild_repr_up_modes_with_refines_cc], the flow of the first rebuilt
   unit as FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o
   has it.

   The examples are computed on goals ([vm_compute]); FieldsExample is an
   instance of the statements, its premises computed in the form in which
   the statements have them. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaRenameApartSpec FlambdaKindModel
  FlambdaModel FlambdaPrimitiveModel FlambdaBindersSpec FlambdaWellFormedSpec
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperFlowSpec FlambdaReaperRebuildSpec FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresReachSpec
  FlambdaReaperUnboxingRefinesClosuresWrapsSpec
  FlambdaReaperUnboxingRefinesClosuresOverSpec
  FlambdaReaperUnboxingRefinesClosuresParamsSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesClosuresHeldSimProofs
  FlambdaReaperUnboxingRefinesClosuresHeldRebuildProofs
  FlambdaReaperUnboxingRefinesClosuresHeldSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaNameAbstractionSpec
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs FlambdaFreshQuantifierSpec
  FlambdaReaperUnboxingRefinesClosuresOverProofs
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaReaperTypesProofs.
Import ListNotations.

(* ======================================================================== *)
(* With no carrier                                                          *)
(* ======================================================================== *)

Section NoCarrier.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
Variable my_closures : finite_map variable.
Variable nr : code_id -> bool.
Variable up : code_id -> bool.
Variable callp : finite_map (list decision * bool) -> apply_expr -> bool.

Lemma no_held_nil (zs : list variable) : no_held [] zs = true.
Proof. unfold no_held. apply forallb_forall. intros z _. reflexivity. Qed.

Lemma not_held_nil (s : simple) : not_held [] s = true.
Proof. destruct s; reflexivity. Qed.

Lemma not_held_cont_nil (k : continuation) : not_held_cont [] k = true.
Proof. reflexivity. Qed.

Lemma params_fit_b_nil (ps : list variable) : params_fit_b [] [] ps = true.
Proof. induction ps as [ | p ps IH]; [ reflexivity | exact IH ]. Qed.

Lemma args_fit_b_nil (kinds : finite_map flambda_kind) (args : list simple) :
  args_fit_b sol [] kinds [] args = true.
Proof.
  induction args as [ | s args IH]; [ reflexivity | ].
  cbn [args_fit_b hd tl]. rewrite not_held_nil. exact IH.
Qed.

Lemma held_apply_cont_ok_nil (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (ac : apply_cont) :
  held_apply_cont_ok sol unboxed changed [] [] kinds C ac
  = apply_cont_ok_w unboxed changed C ac.
Proof.
  unfold held_apply_cont_ok. unfold kshapes. cbn [lookup].
  rewrite args_fit_b_nil, andb_true_r. reflexivity.
Qed.

Abbreviation g_expr kinds C e :=
  (repr_expr_g F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up callp kinds C e).
Abbreviation h_expr kinds C e :=
  (repr_expr_h F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up callp [] [] kinds C e).

Lemma g_within_h :
  (∀ e : expr, ∀ kinds C, g_expr kinds C e = true -> h_expr kinds C e = true)
  ∧ (∀ h : continuation_handler, ∀ kinds C k ds,
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp kinds C ds h
       = true ->
       repr_handler_h F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp [] [] kinds C k ds h
       = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH kinds C H.
    cbn [repr_expr_g repr_expr_h] in *.
    apply andb_true_iff in H as [H Hb]. apply andb_true_iff in H as [Hk H].
    rewrite Hk, (IH _ _ Hb), no_held_nil, H. reflexivity.
  - (* Let_static *)
    intros bindings body IHcode IH kinds C H.
    cbn [repr_expr_g repr_expr_h] in *.
    apply andb_true_iff in H as [Hbs Hb].
    apply andb_true_iff. split; [ | exact (IH _ _ Hb) ].
    apply andb_true_iff. split;
      [ | apply forallb_forall; intros k _; reflexivity ].
    apply andb_true_iff. split; [ exact Hbs | apply no_held_nil ].
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH kinds C H.
    cbn [repr_expr_g repr_expr_h] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hh Hb].
    apply andb_true_iff. split; [ exact (IHh _ _ _ _ Hh) | exact (IH _ _ Hb) ].
  - (* Let_cont_recursive *)
    intros handlers body IHh IH kinds C H.
    cbn [repr_expr_g repr_expr_h] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hhs Hb].
    rewrite (IH _ _ Hb), andb_true_r.
    rewrite forallb_forall in Hhs |- *. intros [k h] Hin.
    exact (IHh k h Hin _ _ _ _ (Hhs _ Hin)).
  - (* Apply *)
    intros ap kinds C H. cbn [repr_expr_g repr_expr_h] in *.
    rewrite no_held_nil, H. reflexivity.
  - (* Apply_cont *)
    intros ac kinds C H. cbn [repr_expr_g repr_expr_h] in *.
    rewrite held_apply_cont_ok_nil. exact H.
  - (* Switch *)
    intros scrutinee arms kinds C H. cbn [repr_expr_g repr_expr_h] in *.
    apply andb_true_iff in H as [Hs Harms]. rewrite Hs, not_held_nil.
    cbn [andb]. rewrite forallb_forall in Harms |- *. intros [z ac] Hin.
    rewrite held_apply_cont_ok_nil. exact (Harms _ Hin).
  - (* Invalid *)
    intros kinds C _. reflexivity.
  - (* Handler *)
    intros params md handler IH kinds C k ds H.
    cbn [repr_handler_g repr_handler_h] in *.
    apply andb_true_iff in H as [H Hb].
    apply andb_true_iff. split; [ | exact (IH _ _ Hb) ].
    apply andb_true_iff. split; [ exact H | ].
    unfold kshapes. cbn [lookup]. apply params_fit_b_nil.
Qed.

End NoCarrier.

Theorem repr_held_holds_up : repr_held_holds_up_statement.
Proof.
  intros nr up is_local F T cannot_change code_deps dominated to_unbox tcr
    reach rem e.
  unfold repr_up_unboxing_nr, repr_held_unboxing_nr. cbv zeta. intros H.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  rewrite (proj1 (g_within_h _ _ _ _ _ _ _ _ _ _ _ _) e [] [] H).
  unfold held_names_ok. reflexivity.
Qed.

(* ======================================================================== *)
(* The construction for units                                               *)
(* ======================================================================== *)

(* The rebuilt unit of the fragment refines the first rebuild, for any
   rewriting of what the parameters kept state, where the flow of the run
   of the first is as [reach] and [rem] say: the two are related by [rv],
   with the names of [M'] and the carriers ([MH]). *)
Lemma rebuild_repr_held_modes_with_refines_cc (types : subkinds_rewriting)
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node) (pdc : bool)
    (nr : code_id -> bool) (reach : bool -> variable -> code_id -> bool)
    (rem up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  repr_held_unboxing_nr nr up held held_conts is_local
    (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
    dominated to_unbox tcr reach rem e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  flow_run (fun b f id => reach b f id = true)
    (fun id : code_id => rem id = true)
    (State
       (rebuild_unit_cc_with types (traverse_unit flag u e)
          (solution_of_tables T) (fun n => mem_node n cannot_change)
          (unit_code_deps flag u e) pdc e)
       [] [] empty_static_env empty_heap no_reads) ->
  program_refines
    (rebuild_unit_cc_with types (traverse_unit flag u e)
       (solution_of_tables T) (fun n => mem_node n cannot_change)
       (unit_code_deps flag u e) pdc e)
    (rebuild_unit_unbox_repr_mode_with types true is_local
       (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
       dominated to_unbox tcr pdc e).
Proof.
  intros Hslots Hfragment Hclosed Hrepr Hcheck Hflow.
  set (F := traverse_unit flag u e) in *.
  unfold repr_held_unboxing_nr in Hrepr. cbv zeta in Hrepr.
  apply andb_true_iff in Hrepr as [Hrepr Hheld].
  apply andb_true_iff in Hrepr as [Hrepr Huses].
  pose proof (unit_unboxed_fields_fresh F T dominated to_unbox e)
    as [Hdistinct Hfresh].
  pose proof (unboxed_fields_of_names_fresh F T (bound_code_my_closures e)
                dominated to_unbox
                (FlambdaNameAbstractionSpec.fresh_name (names_of e)))
    as Hnext.
  cbv zeta in Hnext. destruct Hnext as (Hnext & _ & _).
  unfold rebuild_unit_unbox_repr_mode_with, rebuild_unit_cc_with
    in Hflow |- *.
  destruct (unit_unboxed_fields F T dominated to_unbox e) as [unboxed next]
    eqn:Hunboxed.
  assert (Hnext' : (FlambdaNameAbstractionSpec.fresh_name (names_of e)
                    <= next)%positive).
  { unfold unit_unboxed_fields in Hunboxed. rewrite Hunboxed in Hnext.
    exact Hnext. }
  clear Hnext.
  cbn [fst] in Hrepr, Huses, Hdistinct, Hfresh, Hheld, Hflow |- *.
  set (changed := unit_changed_representations is_local F T dominated
                    to_unbox tcr e) in *.
  pose proof (check_closed_sound is_local F T Hclosed) as Hcl.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts flag u e True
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
    rewrite (FlambdaReaperUnboxingRefinesCallsProofs.add_usages_unboxed F T _
               unboxed _ _ true Huses Hxu)
      in Hbase.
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
    { rewrite (FlambdaReaperUnboxingRefinesCallsProofs.add_usages_unboxed F T
                 _ unboxed _ _ true Huses Hy).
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
  assert (Hmc : ∀ (id : code_id) (mc : variable),
            lookup id (bound_code_my_closures e) = Some mc ->
            among mc (field_variables unboxed) = false).
  { intros id mc H. apply Hfresh.
    exact (proj1 bound_my_closures_in e id mc (lookup_in id mc _ H)). }

  unfold held_names_ok in Hheld. apply andb_true_iff in Hheld as [Hhv Hhk].
  rewrite forallb_forall in Hhv, Hhk.
  assert (Hheld_ok : ∀ (x : variable) (shs : shape),
            lookup x held = Some shs ->
            fields_of unboxed x = None
            ∧ changed_of_node changed (Node_variable x) = None
            ∧ among x (field_variables unboxed) = false
            ∧ (x < FlambdaNameAbstractionSpec.fresh_name (names_of e))
                %positive).
  { intros x shs Hx. pose proof (Hhv (x, shs) (lookup_in _ _ _ Hx)) as H.
    cbn beta iota in H.
    apply andb_true_iff in H as [H H4]. apply andb_true_iff in H as [H H3].
    apply andb_true_iff in H as [H1 H2].
    split; [ destruct (fields_of unboxed x); [ discriminate H2 | reflexivity ]
           | ].
    split; [ destruct (changed_of_node changed (Node_variable x));
             [ discriminate H3 | reflexivity ] | ].
    split; [ apply negb_true_iff in H4; exact H4 | ].
    apply among_In in H1.
    assert (Hle : (x <= fold_right Pos.max 1 (names_of e))%positive)
      by (apply FlambdaReaperUnboxingRefinesProofs.fold_max_le;
          unfold names_of; apply in_or_app; left; exact H1).
    unfold FlambdaNameAbstractionSpec.fresh_name. lia. }
  assert (Hconts_ff : ∀ k : continuation,
            k ∈ map fst held_conts ->
            k <> FlambdaNameAbstractionSpec.fresh_name (names_of e)).
  { intros k Hk Heq. apply in_map_iff in Hk as ([k' os] & Hk' & Hin).
    cbn [fst] in Hk'. subst k'.
    pose proof (Hhk _ Hin) as H. cbn beta iota in H.
    apply andb_true_iff in H as [H _]. apply among_In in H.
    assert (Hle : (k <= fold_right Pos.max 1 (names_of e))%positive)
      by (apply FlambdaReaperUnboxingRefinesProofs.fold_max_le;
          unfold names_of; apply in_or_app; right; exact H).
    rewrite Heq in Hle. unfold FlambdaNameAbstractionSpec.fresh_name in Hle.
    lia. }
  pose proof (proj1 (rebuild_rv F (solution_of_tables T)
                       (fun n => mem_node n cannot_change)
                       (unit_code_deps flag u e) pdc
                       (static_names code_ids_bound e) (bound_code_metadata e)
                       unboxed changed (bound_code_my_closures e)
                       (FlambdaNameAbstractionSpec.fresh_name (names_of e))
                       next noted deps cds (unit_kept e) (unit_codes e)
                       (static_names symbols_of_binding e) is_local nr types
                       reach rem up
                       (repr_call_u F (solution_of_tables T)
                          (fun n => mem_node n cannot_change)
                          (unit_code_deps flag u e)
                          (static_names code_ids_bound e)
                          (bound_code_metadata e) unboxed changed
                          (bound_code_my_closures e) nr reach rem up)
                       held held_conts Hcl Hslots Hfields_read Hreads_found
                       Hheld_ok Hconts_ff
                       (call_rebuilt_u F (solution_of_tables T)
                          (fun n => mem_node n cannot_change)
                          (unit_code_deps flag u e) pdc
                          (static_names code_ids_bound e)
                          (bound_code_metadata e) unboxed changed
                          (bound_code_my_closures e)
                          (FlambdaNameAbstractionSpec.fresh_name (names_of e))
                          next nr types reach rem up Hmc))
                e empty_env empty_unbox_env [] None (unit_conts u))
    as Hrv.
  refine (rv_refines_flow (MH (M' unboxed changed) held) _
            (CHf unboxed changed) _ _ _ _ _ _
            (fun x => lookup x held) _ _ _ (kshapes held_conts)
            (map fst held_conts) (no_carriers_out held_conts) _ _ _ Hflow).
  - rewrite field_variables_MH, field_variables_M'. exact Hdistinct.
  - intros x r H. destruct (lookup x held) as [shs | ] eqn:Hx.
    + exact (fields_of_MH_held _ _ x shs Hx).
    + rewrite (fields_of_MH _ _ x Hx). exact (CHf_M unboxed changed x r H).
  - intros x r H. rewrite field_variables_MH.
    exact (CHf_fresh unboxed changed x r H).
  - intros x shs H. exact (fields_of_MH_held _ _ x shs H).
  - intros x shs H. rewrite field_variables_MH, field_variables_M'.
    exact (proj1 (proj2 (proj2 (Hheld_ok x shs H)))).
  - intros x shs H. unfold CHf.
    destruct (among x (field_variables unboxed)); [ reflexivity | ].
    exact (proj1 (proj2 (Hheld_ok x shs H))).
  - apply Hrv.
    + split; try reflexivity.
      * intros k ds b H. discriminate H.
      * intros k _. split; reflexivity.
    + exact Hrepr.
    + intros z Hz. exact (Hfresh z Hz).
    + exact Hedges.
    + intros k Hk.
      assert (Hle : (k <= fold_right Pos.max 1 (names_of e))%positive)
        by (apply FlambdaReaperUnboxingRefinesProofs.fold_max_le;
            unfold names_of; apply in_or_app; right; exact Hk).
      unfold FlambdaNameAbstractionSpec.fresh_name in Hnext' |- *.
      split; intros ->; lia.
    + intros k Hk Hl. apply in_map_iff in Hk as ([k' os] & Hk' & Hin).
      cbn [fst] in Hk'. subst k'.
      pose proof (Hhk _ Hin) as H. cbn beta iota in H.
      apply andb_true_iff in H as [_ H]. apply negb_true_iff in H.
      apply among_In in Hl. rewrite Hl in H. discriminate H.
    + exact (proj1 (hoc_preserved F (solution_of_tables T)
                      (fun n => mem_node n cannot_change)
                      (unit_code_deps flag u e) pdc
                      (static_names code_ids_bound e) (bound_code_metadata e)
                      unboxed changed
                      (FlambdaNameAbstractionSpec.fresh_name (names_of e))
                      types held held_conts Hheld_ok Hconts_ff)
             e empty_env
             (proj1 (reprh_hoc F (solution_of_tables T)
                       (fun n => mem_node n cannot_change)
                       (unit_code_deps flag u e)
                       (static_names code_ids_bound e) (bound_code_metadata e)
                       unboxed changed (bound_code_my_closures e) nr up
                       (repr_call_u F (solution_of_tables T)
                          (fun n => mem_node n cannot_change)
                          (unit_code_deps flag u e)
                          (static_names code_ids_bound e)
                          (bound_code_metadata e) unboxed changed
                          (bound_code_my_closures e) nr reach rem up)
                       held held_conts)
                e [] [] Hrepr)).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem rebuild_repr_held_refines_cc :
  rebuild_repr_held_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    held held_conts Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_held_modes_with_refines_cc None flag is_local u e
           T cannot_change dominated to_unbox tcr pdc nr
           (flow_reach2
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           up held held_conts Hslots Hfrag Hclosed Hrepr Hcheck
           (FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o flag
              is_local u _ T1 Hslots Hfrag1 Hclosed1 Hlrs1)).
Qed.

Theorem rebuild_repr_held_local : rebuild_repr_held_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    held held_conts Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_held_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr pdc nr up held held_conts
              Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_held_observably :
  rebuild_repr_held_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    held held_conts Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_held_local flag is_local u e T T1 cannot_change
           dominated to_unbox tcr pdc nr up held held_conts Hslots Hfrag Hany
           Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

Theorem rebuild_repr_held_with_types_refines_cc :
  rebuild_repr_held_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    held held_conts Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_held_modes_with_refines_cc
           (FlambdaReaperTypes.subkinds_of_context
              (FlambdaReaperTypes.plain_context is_local
                 (traverse_unit flag u e) T [])
              (unit_code_deps flag u e) e)
           flag is_local u e T cannot_change dominated to_unbox tcr b nr
           (flow_reach2
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           up held held_conts Hslots Hfrag Hclosed Hrepr Hcheck
           (FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o flag
              is_local u _ T1 Hslots Hfrag1 Hclosed1 Hlrs1)).
Qed.

Theorem rebuild_repr_held_with_types_local :
  rebuild_repr_held_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    held held_conts Hleast Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs
    Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperTypesProofs
            .rebuild_cc_with_types_refines_observably_local
              flag is_local u e T [] cannot_change b Hleast Hslots Hfrag Hany
              Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_held_with_types_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr b nr up held held_conts
              Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_held_with_types_observably :
  rebuild_repr_held_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    held held_conts Hleast Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed
    Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_held_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox tcr b nr up held held_conts Hleast
           Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Theorem repr_held_example : repr_held_example_statement.
Proof.
  split; vm_compute; reflexivity.
Qed.

Theorem repr_held_example_instance : repr_held_example_instance_statement.
Proof.
  assert (Hrepr : repr_flow_held_nr (fun _ => false) (fun _ => false)
                    HeldExample.held HeldExample.held_conts Examples.no_local
                    (traverse_unit Auto Examples.interface
                       FieldsExample.unit_expr)
                    FieldsExample.tables []
                    (unit_code_deps Auto Examples.interface
                       FieldsExample.unit_expr)
                    FieldsExample.dominated FieldsExample.to_unbox
                    FieldsExample.tcr
                    (traverse_unit Auto Examples.interface
                       (first_rebuild Auto Examples.interface
                          FieldsExample.unit_expr FieldsExample.tables [] true))
                    FieldsExample.tables1 FieldsExample.unit_expr
                  = true)
    by (vm_compute; reflexivity).
  assert (Hrebuilt : rebuild_unit_unbox_repr_fixed Examples.no_local
                       (traverse_unit Auto Examples.interface
                          FieldsExample.unit_expr)
                       FieldsExample.tables []
                       (unit_code_deps Auto Examples.interface
                          FieldsExample.unit_expr)
                       FieldsExample.dominated FieldsExample.to_unbox
                       FieldsExample.tcr true FieldsExample.unit_expr
                     = FieldsExample.rebuilt)
    by (vm_compute; reflexivity).
  assert (Hcc : program_refines
                  (first_rebuild Auto Examples.interface
                     FieldsExample.unit_expr FieldsExample.tables [] true)
                  FieldsExample.rebuilt).
  { rewrite <- Hrebuilt.
    apply (rebuild_repr_held_refines_cc Auto Examples.no_local
             Examples.interface FieldsExample.unit_expr FieldsExample.tables
             FieldsExample.tables1 [] FieldsExample.dominated
             FieldsExample.to_unbox FieldsExample.tcr true (fun _ => false)
             (fun _ => false) HeldExample.held HeldExample.held_conts);
      [ exact no_local_slots | | | | | | exact Hrepr | ];
      vm_compute; reflexivity. }
  assert (Hobs : program_refines_observably FieldsExample.unit_expr
                   FieldsExample.rebuilt).
  { rewrite <- Hrebuilt.
    apply (rebuild_repr_held_observably Auto Examples.no_local
             Examples.interface FieldsExample.unit_expr FieldsExample.tables
             FieldsExample.tables1 [] FieldsExample.dominated
             FieldsExample.to_unbox FieldsExample.tcr true (fun _ => false)
             (fun _ => false) HeldExample.held HeldExample.held_conts);
      [ exact no_local_slots | left; intros f; reflexivity | | | | | | | |
      | | | | | exact Hrepr | ];
      vm_compute; reflexivity. }
  do 6 (split; [ vm_compute; reflexivity | ]).
  split; [ exact Hcc | exact Hobs ].
Qed.
