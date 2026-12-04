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

(* The proofs of FlambdaReaperWrapperScheduleTraversalSpec.v: those of
   FlambdaReaperWrapperShapeProofs.v, FlambdaReaperWrapperAutoProofs.v,
   FlambdaReaperWrapperUnknownProofs.v and
   FlambdaReaperWrapperDerivedProofs.v, with the statements of
   FlambdaReaperWrapperScheduleSpec.v and the checks of the tables of the
   schedule in place of those of a least solution, and the lemmas of the
   check of code that never returns of FlambdaReaperWrapperDerivedProofs.v
   ([CheckNeverReturns]), which are stated of [wrapper_facts] and of the
   checks of the widgets and of the witnesses of known arity. The two
   checks of the calls of unknown arity are proved as those of known
   arity of
   FlambdaReaperScheduleProofs.v ([winv]) and
   FlambdaReaperNeverReturnsScheduleProofs.v ([known_source_s]), with the
   field of unknown arity. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionProofs
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec FlambdaReaperWrapperShapeSpec
  FlambdaReaperWrapperAutoSpec FlambdaReaperWrapperUnknownSpec
  FlambdaReaperWrapperDerivedSpec FlambdaReaperScheduleSpec
  FlambdaReaperWrapperScheduleSpec
  FlambdaReaperWrapperScheduleTraversalSpec.
From OxCamlFlambda2 Require Import FlambdaBindersSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildProofs FlambdaMapProofs
  FlambdaReaperFlowProofs
  FlambdaReaperLeastProofs FlambdaReaperCallingConventionsProofs
  FlambdaReaperScheduleProofs FlambdaReaperWrapperShapeProofs
  FlambdaReaperWrapperAutoProofs FlambdaReaperWrapperUnknownProofs
  FlambdaReaperWrapperDerivedProofs FlambdaReaperWrapperScheduleProofs
  FlambdaReaperWrapperProofs
  FlambdaReaperNeverReturnsScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SC.
  Import FlambdaReaperScheduleProofs.
  Abbreviation reached_support := reached_support (only parsing).
  Abbreviation reached_reading_field := reached_reading_field
    (only parsing).
  Abbreviation next_stage_incl := next_stage_incl (only parsing).
  Abbreviation next_stage_concludes := next_stage_concludes (only parsing).
  Abbreviation holds_empty := holds_empty (only parsing).
  Abbreviation schedule_apply_widgets := schedule_apply_widgets
    (only parsing).
End SC.
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation read_only := read_only (only parsing).
  Abbreviation ro_alias := ro_alias (only parsing).
  Abbreviation ro_propagate := ro_propagate (only parsing).
  Abbreviation ro_if_any_source := ro_if_any_source (only parsing).
  Abbreviation ro_accessor := ro_accessor (only parsing).
  Abbreviation ro_parameter_to := ro_parameter_to (only parsing).
  Abbreviation ro_parameter_base := ro_parameter_base (only parsing).
  Abbreviation ro_constructor := ro_constructor (only parsing).
  Abbreviation ro_any_source := ro_any_source (only parsing).
  Abbreviation ro_zero_alloc := ro_zero_alloc (only parsing).
  Abbreviation ro_if_used := ro_if_used (only parsing).
  Abbreviation ro_use := ro_use (only parsing).
  Abbreviation only_read_into_read_only := only_read_into_read_only
    (only parsing).
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
  Abbreviation into_nodes := AutoWidgets.into_nodes (only parsing).
End LP.
Module WA.
  Import FlambdaReaperWrapperAutoProofs.
  Abbreviation alias_in := alias_in (only parsing).
  Abbreviation propagate_in := propagate_in (only parsing).
  Abbreviation if_any_source_in := if_any_source_in (only parsing).
  Abbreviation accessor_in := accessor_in (only parsing).
  Abbreviation constructor_in := constructor_in (only parsing).
  Abbreviation parameter_in := parameter_in (only parsing).
  Abbreviation any_source_of := any_source_of (only parsing).
  Abbreviation derive_dominated_checked := derive_dominated_checked
    (only parsing).
End WA.
Module UA.
  Import FlambdaReaperWrapperUnknownProofs.
  Abbreviation uwit := UnknownArity.uwit (only parsing).
  Abbreviation wit_fact := UnknownArity.wit_fact (only parsing).
  Abbreviation unit_unknown := UnknownArity.unit_unknown (only parsing).
  Abbreviation unknown_read_only := UnknownArity.unknown_read_only
    (only parsing).
  Abbreviation unknown_not_local := unknown_not_local (only parsing).
  Abbreviation constructor_of := constructor_of (only parsing).
End UA.
Module WSh.
  Import FlambdaReaperWrapperShapeProofs.
  Abbreviation traverse_argument_reads := traverse_argument_reads
    (only parsing).
End WSh.
Module WD.
  Import FlambdaReaperWrapperDerivedProofs.
  Abbreviation derive_to_unbox_fixed_checked :=
    derive_to_unbox_fixed_checked (only parsing).
  Abbreviation wrapper_fails_pos := wrapper_fails_pos (only parsing).
  Abbreviation code_calls_in_unit := CheckNeverReturns.code_calls_in_unit
    (only parsing).
  Abbreviation no_return := CheckNeverReturns.no_return (only parsing).
End WD.
Module WP.
  Import FlambdaReaperWrapperProofs.
  Abbreviation decision_at_unbox := decision_at_unbox (only parsing).
  Abbreviation arm_chain_unit_wf := arm_chain_unit_wf (only parsing).
  Abbreviation unit_facts := unit_facts (only parsing).
  Abbreviation unit_codes_edges := unit_codes_edges (only parsing).
  Abbreviation used_code_live := used_code_live (only parsing).
End WP.
Module NRS.
  Import FlambdaReaperNeverReturnsScheduleProofs.
  Abbreviation schedule_known_witnesses := schedule_known_witnesses
    (only parsing).
End NRS.
Module CSP.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
  Abbreviation schedule_used_code_ids := schedule_used_code_ids
    (only parsing).
End CSP.
Module WSP.
  Import FlambdaReaperWrapperScheduleProofs.
  Abbreviation schedule_arm_needs_no_source := schedule_arm_needs_no_source
    (only parsing).
  Abbreviation schedule_arm_needs_no_source_auto :=
    schedule_arm_needs_no_source_auto (only parsing).
  Abbreviation schedule_indirect_arm_needs_no_source :=
    schedule_indirect_arm_needs_no_source (only parsing).
  Abbreviation schedule_kept_result_never_unboxed :=
    schedule_kept_result_never_unboxed (only parsing).
  Abbreviation schedule_fix_arm_never_returns :=
    schedule_fix_arm_never_returns (only parsing).
  Abbreviation schedule_indirect_fix_arm_never_returns :=
    schedule_indirect_fix_arm_never_returns (only parsing).
  Abbreviation wrapper_facts_of_schedule := wrapper_facts_of_schedule
    (only parsing).
End WSP.

Abbreviation unknown := (Field_call_witness Unknown_arity_code_pointer).

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* A premise of a rule, in the context. *)
Ltac prem := unfold_rels; first [ reflexivity | eassumption ].

(* ======================================================================== *)
(* [check_unknown_widgets]                                                  *)
(* ======================================================================== *)

Section Widgets.

Variable is_local : field -> bool.
Variable F : facts.
(* The node that the widgets are read off. *)
Variable n : node.
Hypothesis Hunknown : is_local unknown = false.

(* [a] is read off [n] with the field of unknown arity, and gets a source
   from that read only or from aliases that hold where [n] has any
   source. *)
Definition uwidget_of (a : node) : Prop :=
  LP.read_only F a unknown n true ∧ (a, unknown, n) ∈ f_accessor F.

(* What two widgets have of a stage, the one of the other. *)
Definition uwinv (U : tables) : Prop :=
  ∀ a a' : node,
    uwidget_of a -> uwidget_of a' ->
    (∀ from : node,
       mem_pair a from (t_alias U) = true ->
       mem_pair a' from (t_alias U) = true
       ∨ mem_node a' (t_any_source U) = true)
    ∧ (mem_node a (t_any_source U) = true ->
       mem_node a' (t_any_source U) = true)
    ∧ (∀ y : node,
         mem_pair a y (t_sources U) = true ->
         mem_pair a' y (t_sources U) = true).

(* A step concludes of a widget what it concludes of the other: the
   rules read the same tuples and the same guards. *)
Lemma uwinv_reached (U : tables) : reached is_local F U -> uwinv U.
Proof.
  induction 1 as [ | first second U U' HU IH Hn].
  - intros a a' _ _. cbn.
    split; [ | split ]; intros; discriminate.
  - intros a a' [Ra Aa] [Ra' Aa'].
    destruct (IH a a' (conj Ra Aa) (conj Ra' Aa')) as (IA & IB & ID).
    destruct (IH a' a (conj Ra' Aa') (conj Ra Aa)) as (_ & IB' & _).
    pose proof (fun b => SC.next_stage_incl _ _ _ _ _ _ b Hn) as Hup.
    pose proof (fun b => SC.next_stage_concludes _ _ _ _ _ _ b Hn) as Hcn.
    cbv beta in Hup, Hcn.
    assert (HA : ∀ from : node,
               mem_pair a from (t_alias U') = true ->
               mem_pair a' from (t_alias U') = true
               ∨ mem_node a' (t_any_source U') = true).
    { intros from Hal.
      apply (proj1 (Hn (Atom_alias a from))) in Hal as [Hal | Hc].
      - destruct (IA from Hal) as [H | H];
          [ left; exact (Hup (Atom_alias a' from) H)
          | right; exact (Hup (Atom_any_source a') H) ].
      - inversion Hc; subst; unfold_rels.
        + exfalso. eapply (LP.ro_alias _ _ _ _ _ Ra). eassumption.
        + exfalso. eapply (LP.ro_propagate _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (_, a, _) ∈ f_alias_if_any_source F |- _ =>
              destruct (LP.ro_if_any_source _ _ _ _ _ Ra _ _ H) as [_ ->]
          end.
          right. apply (Hcn (Atom_any_source a')).
          eapply cn_any_source_accessor; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          eapply cn_alias_constructor_usage; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          eapply cn_alias_accessor_source; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + match goal with
          | H : mem_field_node ?r a (t_reading_field U) = true |- _ =>
              destruct (SC.reached_reading_field _ _ _ _ _ HU H)
                as (b & Hb & Hl)
          end.
          destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ Hb) as [-> ->].
          congruence.
        + exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption. }
    assert (HB : mem_node a (t_any_source U') = true ->
                 mem_node a' (t_any_source U') = true).
    { intros Has.
      apply (proj1 (Hn (Atom_any_source a))) in Has as [Has | Hc];
        [ exact (Hup (Atom_any_source a') (IB Has)) | ].
      inversion Hc; subst; unfold_rels.
      - exfalso. eapply (LP.ro_any_source _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_zero_alloc _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_if_used _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : mem_pair a ?from (t_alias U) = true,
          H' : mem_node ?from (t_any_source U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ apply (Hcn (Atom_any_source a'));
              eapply cn_any_source_alias; prem
            | exact (Hup (Atom_any_source a') Has') ]
        end.
      - exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : (a, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
        end.
        apply (Hcn (Atom_any_source a')).
        eapply cn_any_source_accessor; prem.
      - exfalso. eapply (LP.ro_use _ _ _ _ _ Ra). eassumption. }
    assert (HD : ∀ y : node,
               mem_pair a y (t_sources U') = true ->
               mem_pair a' y (t_sources U') = true).
    { intros y Hs.
      apply (proj1 (Hn (Atom_sources a y))) in Hs as [Hs | Hc];
        [ exact (Hup (Atom_sources a' y) (ID y Hs)) | ].
      inversion Hc; subst; unfold_rels.
      - exfalso. eapply (LP.ro_constructor _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_parameter_base _ _ _ _ _ Ra). eassumption.
      - assert (Hna' : mem_node a' (t_any_source U) = false).
        { apply Bool.not_true_iff_false. intros Hx. apply IB' in Hx.
          congruence. }
        match goal with
        | H : mem_pair a ?from (t_alias U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ | rewrite Has' in Hna'; discriminate Hna' ]
        end.
        apply (Hcn (Atom_sources a' y)).
        eapply cn_sources_alias; prem. }
    split; [ exact HA | split; [ exact HB | exact HD ] ].
Qed.

End Widgets.

Theorem schedule_traverse_unknown_widgets :
  schedule_traverse_unknown_widgets_statement.
Proof.
  intros flag is_local u e T Hslots [Hreach _].
  pose proof (UA.unknown_not_local is_local Hslots) as Hu.
  unfold check_unknown_widgets. apply forallb_forall.
  intros [[a f] n] Hacc. apply forallb_forall.
  intros [[a' f'] n'] Hacc'. cbn beta iota.
  destruct (field_eqb f unknown && field_eqb f' f && node_eqb n' n) eqn:E;
    [ | reflexivity ].
  apply andb_true_iff in E as [E Hn]. apply andb_true_iff in E as [Hf Hf'].
  apply field_eqb_eq in Hf, Hf'. apply node_eqb_eq in Hn. subst.
  pose proof (LP.only_read_into_read_only _ _ _ _ _
                (UA.unknown_read_only flag u e _ _ Hacc)) as Hro.
  pose proof (LP.only_read_into_read_only _ _ _ _ _
                (UA.unknown_read_only flag u e _ _ Hacc')) as Hro'.
  destruct (uwinv_reached is_local _ n Hu T Hreach a a' (conj Hro Hacc)
              (conj Hro' Hacc'))
    as (_ & HB & HD).
  destruct (uwinv_reached is_local _ n Hu T Hreach a' a (conj Hro' Hacc')
              (conj Hro Hacc))
    as (_ & HB' & _).
  cbn [negb orb]. apply andb_true_iff. split.
  - apply Bool.eqb_true_iff. apply Bool.eq_iff_eq_true.
    split; [ exact HB | exact HB' ].
  - apply forallb_forall. intros [x y] Hin. cbn beta iota.
    destruct (node_eqb x a) eqn:Ex; [ | reflexivity ].
    apply node_eqb_eq in Ex. subst x. cbn.
    exact (HD y (proj2 (mem_pair_In _ _ _) Hin)).
Qed.

(* ======================================================================== *)
(* [check_unknown_witnesses]                                                *)
(* ======================================================================== *)

Section Witnesses.

Variable a : acc.
Variable is_local : field -> bool.
Variable T : tables.
Hypothesis Hloc : is_local_slots_only is_local.
Hypothesis Hsched : schedule_solution is_local (facts_of_list (acc_facts a)) T.
Hypothesis Hwit : ∀ id cd x fct,
  (id, cd) ∈ acc_code_deps a -> x ∈ cd_unknown_arity_call_witnesses cd ->
  fct ∈ acc_facts a ->
  x ∈ LP.into_nodes fct ->
  UA.wit_fact x fct.
Hypothesis Hcid : ∀ id cd x,
  (id, cd) ∈ acc_code_deps a -> x ∈ cd_unknown_arity_call_witnesses cd ->
  Fact_constructor x Field_code_id_of_call_witness (Node_code_id id)
  ∈ acc_facts a.
Hypothesis Hcons : ∀ b from,
  Fact_constructor b unknown from ∈ acc_facts a ->
  UA.uwit a from ∨ Fact_any_source from ∈ acc_facts a.

Abbreviation F := (facts_of_list (acc_facts a)).

Hypothesis Hro : ∀ x n,
  (x, unknown, n) ∈ f_accessor F -> LP.read_only F x unknown n true.

(* A stage with a tuple has every input any source. *)
Lemma inputs_in_u (U : tables) (b : atom) (x : node) :
  reached is_local F U -> holds (solution_of_tables U) b = true ->
  x ∈ f_any_source F -> mem_node x (t_any_source U) = true.
Proof.
  intros HU Hb Hx. destruct HU as [ | f s U0 U HU0 Hn].
  - rewrite SC.holds_empty in Hb. discriminate Hb.
  - apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
    apply cn_any_source_input. exact Hx.
Qed.

(* Nothing is aliased into a witness of unknown arity of a code dep. *)
Lemma no_alias_into_witness_s (U : tables) (id : code_id) (cd : code_dep)
    (x from : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  x ∈ cd_unknown_arity_call_witnesses cd ->
  mem_pair x from (t_alias U) = false.
Proof.
  intros HU Hin Hx.
  destruct (mem_pair x from (t_alias U)) eqn:E; [ exfalso | reflexivity ].
  destruct (SC.reached_support is_local F U HU (Atom_alias x from) E)
    as (f & s & V & HV & _ & Hc).
  pose proof (fun fct => Hwit id cd x fct Hin Hx) as Hk.
  inversion Hc; subst; unfold_rels;
    try match goal with
    | H : mem_field_node ?r _ (t_reading_field V) = true |- _ =>
        destruct (SC.reached_reading_field _ _ _ _ _ HV H)
          as (b0 & Hb0 & _)
    end;
    match goal with
    | H : (_, _) ∈ f_alias _ |- _ =>
      exact (Hk _ (WA.alias_in _ _ _ H) (or_introl eq_refl))
    | H : (_, _, _) ∈ f_propagate _ |- _ =>
      exact (Hk _ (WA.propagate_in _ _ _ _ H) (or_introl eq_refl))
    | H : (_, _, _) ∈ f_alias_if_any_source _ |- _ =>
      exact (Hk _ (WA.if_any_source_in _ _ _ _ H) (or_introl eq_refl))
    | H : (_, _, _) ∈ f_parameter _ |- _ =>
      exact (Hk _ (WA.parameter_in _ _ _ _ H) (or_intror (or_introl eq_refl))
               eq_refl)
    | H : (_, _, _) ∈ f_accessor _ |- _ =>
      exact (Hk _ (WA.accessor_in _ _ _ _ H) (or_introl eq_refl))
    end.
Qed.

(* The one source of a witness of unknown arity of a code dep is
   itself. *)
Lemma witness_sources_s (U : tables) (id : code_id) (cd : code_dep)
    (x s : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  x ∈ cd_unknown_arity_call_witnesses cd ->
  mem_pair x s (t_sources U) = true -> s = x.
Proof.
  intros HU Hin Hx Hs.
  destruct (SC.reached_support is_local F U HU (Atom_sources x s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels; try reflexivity.
  match goal with
  | H : mem_pair ?y ?from (t_alias V) = true |- _ =>
    rewrite (no_alias_into_witness_s V id cd y from HV Hin Hx) in H;
    discriminate H
  end.
Qed.

Section Widget.

Variable x n : node.
Hypothesis Hacc : (x, unknown, n) ∈ f_accessor F.
Hypothesis Hrx : LP.read_only F x unknown n true.

(* An alias of a node read off [n] with the field of unknown arity is
   concluded from a constructor of that field, or comes with any source
   of the node. *)
Lemma uwidget_alias_s (U : tables) :
  reached is_local F U ->
  ∀ from : node,
    mem_pair x from (t_alias U) = true ->
    (∃ b : node, (b, unknown, from) ∈ f_constructor F)
    ∨ mem_node x (t_any_source U) = true.
Proof.
  pose proof (UA.unknown_not_local is_local Hloc) as Hunknown.
  induction 1 as [ | f s U U' HU IH Hn]; intros from Hal.
  - cbn in Hal. discriminate Hal.
  - apply (proj1 (Hn (Atom_alias x from))) in Hal as [Hal | Hc].
    + destruct (IH from Hal) as [H | H]; [ left; exact H | right ].
      exact (SC.next_stage_incl _ _ _ _ _ _ (Atom_any_source x) Hn H).
    + inversion Hc; subst; unfold_rels.
      * exfalso. eapply (LP.ro_alias _ _ _ _ _ Hrx). eassumption.
      * exfalso. eapply (LP.ro_propagate _ _ _ _ _ Hrx). eassumption.
      * match goal with
        | H : (_, x, _) ∈ f_alias_if_any_source F |- _ =>
            destruct (LP.ro_if_any_source _ _ _ _ _ Hrx _ _ H) as [_ ->]
        end.
        right.
        apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
        eapply cn_any_source_accessor; unfold_rels;
          first [ reflexivity | eassumption ].
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hrx). eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        congruence.
      * match goal with
        | H : mem_field_node ?r x (t_reading_field U) = true |- _ =>
            destruct (SC.reached_reading_field _ _ _ _ _ HU H)
              as (b0 & Hb0 & Hl)
        end.
        destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ Hb0) as [-> ->].
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hrx). eassumption.
Qed.

(* A source of [x] is held in the field of unknown arity of a node and is
   a witness of unknown arity of a code dep. *)
Lemma unknown_source_s (s : node) :
  (x, s) ∈ t_sources T ->
  (∃ b, (b, unknown, s) ∈ f_constructor F) ∧ UA.uwit a s.
Proof.
  intros Hs. apply (proj2 (mem_pair_In _ _ _)) in Hs.
  destruct (SC.reached_support is_local F T (proj1 Hsched)
              (Atom_sources x s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels.
  - exfalso. eapply (LP.ro_constructor _ _ _ _ _ Hrx). eassumption.
  - exfalso. eapply (LP.ro_parameter_base _ _ _ _ _ Hrx). eassumption.
  - match goal with
    | Hal : mem_pair x ?from (t_alias V) = true,
      Hsf : mem_pair ?from s (t_sources V) = true,
      Hgf : mem_node ?from (t_any_source V) = false,
      Hgx : mem_node x (t_any_source V) = false |- _ =>
        destruct (uwidget_alias_s V HV from Hal) as [(b & Hb) | Hax];
        [ | rewrite Hax in Hgx; discriminate Hgx ];
        destruct (Hcons _ _ (WA.constructor_in _ _ _ _ Hb))
          as [(id & cd & Hin & Hfrom) | Hany];
        [ pose proof (witness_sources_s V id cd from s HV Hin Hfrom Hsf)
            as Hsf';
          subst s;
          split; [ exists b; exact Hb | exists id, cd; split; assumption ]
        | rewrite (inputs_in_u V (Atom_sources from s) _ HV Hsf
                     (WA.any_source_of _ _ Hany)) in Hgf;
          discriminate Hgf ]
    end.
Qed.

End Widget.

Lemma unknown_witnesses_s : check_unknown_witnesses F T = true.
Proof.
  unfold check_unknown_witnesses. apply forallb_forall.
  intros [[x f] n] Hacc. cbv beta iota.
  destruct (field_eqb f unknown) eqn:Ef; [ | reflexivity ].
  apply field_eqb_eq in Ef. subst f. cbn [negb orb].
  apply forallb_forall. intros [x' s] Hs. cbv beta iota.
  destruct (node_eqb x' x) eqn:Ex; [ | reflexivity ].
  apply node_eqb_eq in Ex. subst x'.
  destruct (mem_node s (t_has_source T)); [ | reflexivity ].
  cbn [negb orb].
  destruct (unknown_source_s x n Hacc (Hro x n Hacc) s Hs)
    as [(b & Hb) (id & cd & Hin & Hx)].
  apply andb_true_intro. split.
  - apply existsb_exists. exists (b, unknown, s). split; [ exact Hb | ].
    rewrite field_eqb_refl, node_eqb_refl. reflexivity.
  - apply existsb_exists.
    exists (s, Field_code_id_of_call_witness, Node_code_id id).
    split; [ exact (UA.constructor_of _ _ _ _ (Hcid _ _ _ Hin Hx)) | ].
    rewrite field_eqb_refl, node_eqb_refl. reflexivity.
Qed.

End Witnesses.

Theorem schedule_traverse_unknown_witnesses :
  schedule_traverse_unknown_witnesses_statement.
Proof.
  intros flag is_local u e T Hloc Hsched.
  destruct (UA.unit_unknown flag u e) as (_ & Hwit & Hcid & Hcons).
  pose proof (fun x n H =>
                LP.only_read_into_read_only _ _ _ _ _
                  (UA.unknown_read_only flag u e x n H)) as Hro.
  rewrite traverse_unit_acc_facts in Hsched, Hro |- *.
  exact (unknown_witnesses_s _ is_local T Hloc Hsched Hwit Hcid Hcons Hro).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_arm_needs_no_source_traversal :
  schedule_arm_needs_no_source_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Hcount Hkinds.
  exact (WSP.schedule_arm_needs_no_source flag is_local u e T
           cannot_change max_unbox_size lambda_lifting dominated to_unbox
           Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwidgets
           (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_traversal :
  schedule_arm_needs_no_source_auto_traversal_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hknown Hcount Hkinds.
  exact (WSP.schedule_arm_needs_no_source_auto is_local u e T
           cannot_change max_unbox_size lambda_lifting dominated to_unbox
           Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox
           (CSP.schedule_used_code_ids Auto is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads Auto u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_indirect_arm_needs_no_source_traversal :
  schedule_indirect_arm_needs_no_source_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Huw Hux Hcount Hkinds.
  exact (WSP.schedule_indirect_arm_needs_no_source flag
           is_local u e T cannot_change max_unbox_size lambda_lifting
           dominated to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox
           Hwidgets (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Huw Hux Hcount Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_traversal :
  schedule_kept_result_never_unboxed_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Hcount Hkinds.
  exact (WSP.schedule_kept_result_never_unboxed flag is_local
           u e T cannot_change max_unbox_size lambda_lifting dominated
           to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwidgets
           (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_end_to_end :
  schedule_arm_needs_no_source_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_arm_needs_no_source_auto_traversal
           is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (NRS.schedule_known_witnesses is_local u e T Hloc Hsched) Hcount
           Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_auto_end_to_end :
  schedule_kept_result_never_unboxed_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_kept_result_never_unboxed_traversal
           Auto is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (SC.schedule_apply_widgets is_local F T Hloc Hsched
              (LP.traverse_widgets_read_only u e))
           (NRS.schedule_known_witnesses is_local u e T Hloc Hsched) Hcount
           Hkinds).
Qed.

Theorem sched_indirect_arm_needs_no_source_auto_end_to_end :
  sched_indirect_arm_needs_no_source_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_indirect_arm_needs_no_source_traversal
           Auto is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (SC.schedule_apply_widgets is_local F T Hloc Hsched
              (LP.traverse_widgets_read_only u e))
           (NRS.schedule_known_witnesses is_local u
              e T Hloc Hsched)
           (schedule_traverse_unknown_widgets Auto is_local u e T Hloc Hsched)
           (schedule_traverse_unknown_witnesses Auto is_local u e T Hloc Hsched)
           Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_derived :
  schedule_arm_needs_no_source_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (schedule_arm_needs_no_source_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_auto_derived :
  schedule_kept_result_never_unboxed_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (schedule_kept_result_never_unboxed_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_indirect_arm_needs_no_source_auto_derived :
  schedule_indirect_arm_needs_no_source_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (sched_indirect_arm_needs_no_source_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_fix_arm_never_returns_auto_derived :
  schedule_fix_arm_never_returns_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds ads
    ap Hin Hkind Har Hfails.
  destruct (WD.wrapper_fails_pos ads _ Hfails)
    as (i & fields & fd & Hads & Hfd & Harm).
  rewrite nth_error_map in Hfd.
  destruct (nth_error
              (unit_callee_decisions F T cannot_change code_deps unboxed e ap)
              i)
    as [[fd' kind] | ] eqn:E; [ | discriminate ].
  cbn in Hfd. injection Hfd as ->.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  pose proof (proj1 (FlambdaReaperCallingConventionsProofs
                       .derive_cannot_change_least F T)) as Hcc.
  pose proof (WA.derive_dominated_checked T)
    as Hdom.
  pose proof (SC.schedule_apply_widgets is_local F T Hloc Hsched
                (LP.traverse_widgets_read_only u e))
    as Hwid.
  pose proof (CSP.schedule_used_code_ids Auto
                is_local u e T Hloc Hsched) as Hcodes.
  pose proof (WSh.traverse_argument_reads Auto u
                e) as Hargs.
  pose proof (NRS.schedule_known_witnesses is_local
                u e T Hloc Hsched) as Hknown.
  destruct (ap_call_kind ap) eqn:Hk.
  1, 3:
    refine (WSP.schedule_fix_arm_never_returns Auto is_local u e
              T cannot_change max_unbox_size lambda_lifting (derive_dominated T)
              to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwid Hcodes
              Hargs Hknown Hcount Hkinds ads ap i fields fd kind Hin _ Har E
              Hads Harm);
    intros Hc; rewrite Hk in Hc; discriminate Hc.
  destruct Hkind as [H | Hlen]; [ exfalso; exact (H eq_refl) | ].
  exact (WSP.schedule_indirect_fix_arm_never_returns Auto
           is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom
           Hunbox Hwid Hcodes Hargs Hknown
           (schedule_traverse_unknown_widgets Auto
              is_local u e T Hloc Hsched)
           (schedule_traverse_unknown_witnesses Auto
              is_local u e T Hloc Hsched)
           Hcount Hkinds ads ap i fields fd kind Hin Hk Hlen E Hads Harm).
Qed.

Theorem schedule_fix_arm_never_returns_auto_derived_full :
  schedule_fix_arm_never_returns_auto_derived_full_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds ads
    ap Hin Hnil Har Hfails.
  destruct (ap_call_kind ap) eqn:Hk.
  1, 3:
    refine (schedule_fix_arm_never_returns_auto_derived is_local u e T
              max_unbox_size
              lambda_lifting Hloc Hslots Hfrag Hsched Hcount Hkinds ads ap Hin
              _ Har Hfails);
    left; rewrite Hk; discriminate.
  pose proof (Hnil eq_refl) as Hne.
  destruct (WD.wrapper_fails_pos ads _ Hfails)
    as (i & fields & fd & Hads & Hfd & Harm).
  rewrite nth_error_map in Hfd.
  destruct (nth_error
              (unit_callee_decisions F T cannot_change code_deps unboxed e ap)
              i)
    as [[fd' kind] | ] eqn:E; [ | discriminate ].
  cbn in Hfd. injection Hfd as ->.
  rewrite <- (WP.decision_at_unbox ads i fields kind
                Hads)
    in Harm.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (WP.arm_chain_unit_wf Auto is_local u e T
           cannot_change max_unbox_size lambda_lifting (derive_dominated T)
           to_unbox Hloc Hslots Hfrag
           (WSP.wrapper_facts_of_schedule is_local _ T Hsched)
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (CSP.schedule_used_code_ids Auto
              is_local u e T Hloc Hsched)
           Hcount Hkinds ads ap Hin
           (schedule_traverse_unknown_witnesses Auto
              is_local u e T Hloc Hsched)
           i fd kind Hk Hne E Harm).
Qed.

Theorem schedule_check_never_returns_auto :
  schedule_check_never_returns_auto_statement.
Proof.
  intros is_local u e T cannot_change unboxed ff changed pdc F code_deps S
    Hloc Hslots Hfrag Hsched Hwf Hcalls id c Hc Hused.
  subst F code_deps S.
  destruct (code_never_returns _ _ id) eqn:Hnr;
    [ cbn [andb] | reflexivity ].
  destruct (WP.unit_facts Auto u e
              (∀ f : field, is_local f = false) Hfrag Hslots)
    as (noted & deps & Hedges & Hconsts & _ & Hnodup & Hids).
  pose proof (fun id c Hc =>
                proj1 (WP.unit_codes_edges
                         _ _ _ _ _ _ _ _ _)
                  e None (unit_conts u) Hedges id c Hc) as Hcode_edges.
  pose proof (proj1 FlambdaReaperRebuildProofs.unit_codes_exn_wf e Hwf id c Hc)
    as Hcwf.
  pose proof (proj1 (WD.code_calls_in_unit u e T cannot_change
                       unboxed id c
                       Hused) e [] Hc) as Hcu.
  pose proof (Hcode_edges id c Hc) as Hce.
  destruct c as [params my_closure ret exn metadata body].
  cbn [FlambdaReaperFlowProofs.code_edges] in Hce.
  destruct Hce as (cd & Hcd & _ & _ & _ & _ & Hlen & _ & _ & Hne & Hbs & Hcc
                   & Hbe).
  pose proof (FlambdaReaperFlowProofs.lookup_nodup_in _ _ _ Hnodup Hcd)
    as Hlookup.
  unfold code_never_returns in Hnr. rewrite Hlookup in Hnr.
  apply existsb_exists in Hnr as (r & Hr & Hno). apply negb_true_iff in Hno.
  cbn [code_exn_handlers_well_formed] in Hcwf.
  apply andb_true_iff in Hcwf as [Hcwf _].
  apply andb_true_iff in Hcwf as [Hways _].
  unfold ways_out_well_formed in Hways. rewrite forallb_forall in Hways.
  assert (Hx : ret ∈ free_continuations body -> raises_to ret body = false).
  { intros H. specialize (Hways ret H). cbv beta in Hways.
    destruct (Pos.eqb ret exn) eqn:E;
      [ apply Pos.eqb_eq in E; congruence | ].
    apply andb_true_iff in Hways as [Hw _]. apply negb_true_iff in Hw.
    exact Hw. }
  apply Bool.not_true_iff_false. intros Hin.
  apply FlambdaMapProofs.among_In in Hin.
  cbn [rebuild_code_u code_return_continuation] in Hin.
  assert (Hcounted :
            conts_counted
              (FlambdaReaperFlowProofs.counts
                 [(exn, [cd_exn cd]); (ret, cd_return cd)])
              body
            = true).
  { unfold FlambdaReaperFlowProofs.counts. cbn [map length]. rewrite Hlen.
    exact Hcc. }
  assert (Hret : lookup ret [(exn, [cd_exn cd]); (ret, cd_return cd)]
                 = Some (cd_return cd)).
  { cbn [lookup Keyed.lookup].
    destruct (Pos.eqb ret exn) eqn:E; [ apply Pos.eqb_eq in E; congruence | ].
    rewrite Pos.eqb_refl. reflexivity. }
  pose proof (WP.used_code_live T
                (CSP.schedule_used_code_ids Auto
                   is_local u e T Hloc Hsched)
                id Hused) as Hlive.
  match type of Hin with
  | context [code_body (match ?x with _ => _ end)] => destruct x
  end; cbn [code_body] in Hin;
  (destruct (existsb _ _); [ destruct Hin | ]);
  exact (proj1 (WD.no_return is_local u e T Hloc
                  (WSP.wrapper_facts_of_schedule is_local _ T Hsched)
                  (SC.schedule_apply_widgets is_local _ T Hloc Hsched
                     (LP.traverse_widgets_read_only u e))
                  (NRS.schedule_known_witnesses is_local u e T Hloc Hsched)
                  _ noted deps Hconsts
                  Hnodup Hids Hcode_edges cannot_change unboxed ff changed pdc)
           body (Some id) _ _ ret (cd_return cd) r Hbe Hcounted Hbs Hlive
           (fun ads ap H => Hcalls ads ap (Hcu ads ap H)) Hret Hr Hno Hx
           _ Hin).
Qed.
