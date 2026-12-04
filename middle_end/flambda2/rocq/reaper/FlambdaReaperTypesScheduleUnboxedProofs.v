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

(* The proofs of FlambdaReaperTypesScheduleUnboxedSpec.v. Nothing here
   needs review.

   The section [Unboxed_sound] of FlambdaReaperTypesProofs.v, repeated
   here as it is, with [types_facts] (FlambdaReaperTypesScheduleProofs.v)
   in place of a least solution: the lemmas of that file that it reads of
   a least solution are those of FlambdaReaperTypesScheduleProofs.v of
   [types_facts], under the same names here. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs
  FlambdaReaperScheduleSpec FlambdaReaperScheduleLocalSpec
  FlambdaReaperTypesScheduleProofs FlambdaReaperTypesScheduleUnboxedSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperTypesScheduleLocalProofs.
Import ListNotations.

Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.

(* The lemmas of FlambdaReaperTypesProofs.v that read a least solution,
   as those of FlambdaReaperTypesScheduleProofs.v of [types_facts]. *)
Local Abbreviation least_either := types_facts (only parsing).
Local Abbreviation least_closed_tables := tf_closed (only parsing).
Local Abbreviation rewrite_sound := rewrite_sound_tf (only parsing).
Local Abbreviation usages_carry_sources := tf_usages_carry_sources
  (only parsing).
Local Abbreviation has_source_sources := tf_has_source_sources
  (only parsing).
Local Abbreviation field_used_top_any_usage := tf_field_used_top_any_usage
  (only parsing).
Local Abbreviation field_used_as_alias := tf_field_used_as_alias
  (only parsing).
Local Abbreviation follow_field_for_set_at := tf_follow_field_for_set_at
  (only parsing).
Local Abbreviation follow_field_for_set_some := tf_follow_field_for_set_some
  (only parsing).
Local Abbreviation refine_keeps := refine_keeps_tf (only parsing).
Local Abbreviation closure_sound := closure_sound_tf (only parsing).

Section Unboxed_sound.

Variable fx : fixes.
Hypothesis Hfix_boxed : fix_boxed fx = true.
Hypothesis Hfix_fields : fix_alias fx = true ∨ fix_deleted_field fx = true.
Hypothesis Hfix_refine : fix_refine fx = true.
Hypothesis Hfix_null : fix_null fx = true.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.
Variable tenv : Typing_env.t.
Variable canon : canon_fn.
Variables statics statics' : static_env.
Variables valuation valuation' : env.
Variable loose : bool.
Variable dominated : list (node * node).
Variable to_unbox : list node.
Variable e : expr.

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).
Local Abbreviation cm := (U.bound_code_my_closures e).
Local Abbreviation unboxed :=
  (fst (U.unit_unboxed_fields F T dominated to_unbox e)).

Hypothesis Hleast : least_either is_local F T.
Hypothesis Hlocal : is_local_slots_only is_local.
Hypothesis Hsets : sets_of_graph G sets.
Hypothesis Hkinds : block_fields_of_one_kind G.
Hypothesis Henv : typing_env_satisfied_strictly statics valuation tenv.
Hypothesis Hfrag : env_in_fragment_with loose valuation tenv.
Hypothesis Halloc : statics_allocated sol statics.
Hypothesis Hst : statics_rebuilt G sol statics statics'.
Hypothesis Hcopies : copies_valued tenv canon valuation valuation'.
Hypothesis Hwhole : loose = true -> static_sets_whole sol statics statics'.
Hypothesis Huses : UCS.check_unboxed_uses F T unboxed = true.

Lemma unboxed_closed : closed is_local G sol.
Proof. exact (least_closed_tables is_local F T Hleast). Qed.

Local Abbreviation Hcl := unboxed_closed.

Lemma rw_sound_arbitrary (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (v v' : value) :
  type_in_fragment_with loose valuation t -> rebuilt_under G sol m v v' ->
  type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v'
    (rewrite_arbitrary fx ctx tenv canon fuel m t).
Proof.
  intros Ht Hv Hsat.
  exact (proj1 (rewrite_sound fx Hfix_boxed Hfix_fields Hfix_refine Hfix_null
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose Hcl Hleast Hlocal Hsets Henv Hfrag Halloc
                  Hst Hcopies Hwhole fuel)
           m t v v' Ht (or_introl Hv) Hsat).
Qed.

Lemma rw_forgets_unknown (fuel : nat) (m : rewrite_metadata)
    (k : flambda_kind) (w' : value) :
  forgets m = true -> kind_of_value w' = k ->
  type_satisfied statics' valuation' w'
    (rewrite_arbitrary fx ctx tenv canon fuel m (unknown k)).
Proof.
  intros Hm Hk.
  apply (rewrite_forgets_not_alias fx is_local F T sets tenv canon statics
           statics' valuation valuation' fuel m (unknown k) w' w' Hm);
    [ destruct k as [ | [] | | ]; reflexivity
    | apply unknown_satisfied; exact Hk
    | reflexivity ].
Qed.

Lemma unboxed_not_local_block (i : nat) (k : flambda_kind) :
  is_local (Field_block i k) = false.
Proof.
  destruct (is_local (Field_block i k)) eqn:H; [ | reflexivity ].
  destruct (Hlocal _ H) as [(w & Hw) | (g & Hg)]; discriminate.
Qed.

(* The type of a leaf, rewritten. *)
Definition leaf_rewritten (ty : flambda_type) (l : unboxed_leaf)
    : flambda_type :=
  let '(path, k, m) := l in
  match m with
  | None =>
    rewrite_arbitrary fx ctx tenv canon (rewrite_fuel tenv (unknown k))
      At_least_one_source_no_usages (unknown k)
  | Some m =>
    rewrite_arbitrary fx ctx tenv canon
      (rewrite_fuel tenv (destructure_path tenv path ty)) m
      (destructure_path tenv path ty)
  end.

(* A type at a level of the unboxing: what it expands to is of the
   fragment, and it holds of the value of the first run there, or is
   unknown. *)
Definition ty_ok (w : value) (ty : flambda_type) : Prop :=
  (∀ e0 : Expanded_type.t,
     expand_head tenv ty = Some e0 ->
     type_in_fragment_with loose valuation (Expanded_type.to_type e0))
  ∧ (type_satisfied statics valuation w ty ∨ ∃ k, ty = unknown k).

(* A level of the unboxing: a value at [n] comes from the allocation [b]
   only, [n] has a use, and [uses] are uses of [n] with a use, which are
   uses of names unboxed. *)
Definition level_ok (n b : node) (uses : list node) : Prop :=
  (∀ a : node, may_come_from sol a n -> s_has_source sol a = true -> a = b)
  ∧ s_has_usage sol n = true
  ∧ (s_any_usage sol n = true ∨ ∀ u : node, u ∈ uses -> s_usages sol n u = true)
  ∧ (∀ u : node, u ∈ uses -> s_has_usage sol u = true)
  ∧ (∀ u : node,
       u ∈ uses ->
       ∃ (x : node) (fs : U.unboxed_fields),
         (x, fs) ∈ unboxed ∧ mem_pair x u (t_usages T) = true).

(* The fields at a level are those that the analysis makes of the fields
   read from the uses. *)
Definition mk_shape (uses : list node) (fields : U.unboxed_fields) : Prop :=
  ∃ (fuel : nat) (block : node) (next : positive),
    fields
    = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel block
             (U.get_fields F T uses) next).

Lemma level_reads (n b : node) (uses : list node) :
  level_ok n b uses ->
  U.get_fields (rc_facts ctx) (rc_tables ctx)
    (U.add_usages_through_function_slots (rc_facts ctx) (rc_tables ctx) cm
       true uses)
  = U.get_fields (rc_facts ctx) (rc_tables ctx) uses.
Proof.
  intros (_ & _ & _ & _ & Hu).
  change (rc_facts ctx) with F. change (rc_tables ctx) with T.
  rewrite (add_usages_of_unboxed F T cm unboxed true uses Huses Hu).
  reflexivity.
Qed.

(* The uses of the level are uses of its allocation, or it has any
   usage. *)
Lemma level_uses (n b : node) (uses : list node) (u : node) :
  level_ok n b uses -> may_come_from sol b n -> u ∈ uses ->
  s_usages sol b u = true ∨ s_any_usage sol b = true.
Proof.
  intros (_ & Hhu & Hus & _) (_ & _ & _ & Hau & Hmu) Hu.
  destruct Hus as [Han | Hus]; [ right; exact (Hau Han) | ].
  exact (Hmu Hhu u (Hus u Hu)).
Qed.

(* A field read from the uses of a level is used by its allocation. *)
Lemma level_field_used (n b : node) (uses : list node) (f : field)
    (use : U.field_use) (from : node) :
  level_ok n b uses -> may_come_from sol b n -> g_constructor G b f from ->
  is_local f = false -> (f, use) ∈ U.get_fields F T uses ->
  s_field_used sol b f = true.
Proof.
  intros Hl Hm Hcons Hloc Hin.
  destruct (URP.get_fields_in F T uses f use Hin)
    as (y & u & Hacc & Hu & Hy).
  apply mem_node_In in Hu.
  destruct (level_uses n b uses u Hl Hm Hu) as [Hbu | Hab].
  - apply (field_used_usage _ _ _ Hcl b f from u y Hcons Hbu Hacc).
    destruct Hy as [Hy | Hy]; [ | exact Hy ].
    exact (has_usage_any _ _ _ Hcl y Hy).
  - exact (field_used_any_usage _ _ _ Hcl b f from Hcons Hab Hloc).
Qed.

(* The metadata of a leaf holds where its field is held. *)
Lemma level_metadata_at (n b : node) (uses : list node) (f : field)
    (use : U.field_use) (from : node) :
  level_ok n b uses -> may_come_from sol b n -> g_constructor G b f from ->
  is_local f = false -> (f, use) ∈ U.get_fields F T uses ->
  metadata_at sol (pattern_metadata ctx (get_single_field_source ctx b f) use)
    from.
Proof.
  intros Hl Hm Hcons Hloc Hin.
  pose proof (get_single_field_source_spec ctx b f) as Hs.
  cbn [plain_context rc_tables rc_facts] in Hs.
  pose proof (get_fields_use F T uses f use Hin) as Hu.
  unfold pattern_metadata.
  destruct (get_single_field_source ctx b f) as [ | s | ].
  - intros a Ha Hhs. exfalso. destruct (Hs from Hcons) as [Hnas Hno].
    destruct Ha as (_ & [Has | Hsrc] & _); [ congruence | ].
    exact (Hno a Hsrc Hhs).
  - intros a Ha Hhs. cbn [describes]. destruct (Hs from Hcons) as [Hnas Hone].
    destruct Ha as (_ & [Has | Hsrc] & _); [ congruence | ].
    exact (Hone a Hsrc Hhs).
  - (* the uses of what the field is read into *)
    assert (Hfrom_any : ∀ y u : node,
              g_accessor G y f u -> mem_node u uses = true ->
              s_any_usage sol b = false ->
              s_alias sol y from = true).
    { intros y u Hacc Hu' Hnb. apply mem_node_In in Hu'.
      destruct (level_uses n b uses u Hl Hm Hu') as [Hbu | Hab];
        [ | congruence ].
      exact (alias_constructor_usage _ _ _ Hcl b u f y from Hcons Hbu Hnb
               Hacc). }
    destruct use as [ | flow_to].
    + destruct Hu as (y & u & Hacc & Hu' & Hay).
      assert (Hafrom : s_any_usage sol from = true).
      { destruct (s_any_usage sol b) eqn:Hab.
        - exact (any_usage_constructor _ _ _ Hcl b f from Hab Hcons Hloc).
        - exact (any_usage_alias _ _ _ Hcl y from Hay
                   (Hfrom_any y u Hacc Hu' eq_refl)). }
      intros a Ha _. destruct Ha as (_ & _ & _ & Hau & _).
      cbn [describes]. exact (Hau Hafrom).
    + destruct Hu as (_ & Hfs & Hnot_any & Hys).
      intros a Ha _. cbn [describes].
      destruct (s_any_usage sol a) eqn:Haa; [ left; reflexivity | right ].
      destruct Ha as (_ & _ & _ & Hau & Hmu).
      assert (Hnf : s_any_usage sol from = false).
      { apply not_true_iff_false. intros H. rewrite (Hau H) in Haa.
        discriminate Haa. }
      assert (Hnb : s_any_usage sol b = false).
      { apply not_true_iff_false. intros H.
        rewrite (any_usage_constructor _ _ _ Hcl b f from H Hcons Hloc)
          in Hnf.
        discriminate Hnf. }
      intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & Hhz).
      cbn [plain_context rc_tables rc_facts] in Hyz, Hhz.
      destruct (Hys y Hy) as (Hhy & u & Hacc & Hu').
      pose proof (Hfrom_any y u Hacc Hu' Hnb) as Halias.
      pose proof (usages_alias _ _ _ Hcl y from z Hyz
                    (Hnot_any y u Hacc Hu' Hfs) Halias Hnf) as Hfz.
      pose proof (has_usage_alias _ _ _ Hcl y from Hhy Halias) as Hhf.
      destruct (Hmu Hhf z Hfz) as [Haz | Haz]; [ | congruence ].
      split; [ exact Haz | exact Hhz ].
Qed.

Lemma expand_unknown (k : flambda_kind) :
  expand_head tenv (unknown k) = Some (Expanded_type.create_unknown k).
Proof. destruct k as [ | [] | | ]; reflexivity. Qed.

(* The alias to a name expands to a type of the fragment. *)
Lemma expand_alias_fragment (t : flambda_type) (s : simple)
    (e0 : Expanded_type.t) :
  get_alias_opt t = Some s -> expand_head tenv t = Some e0 ->
  type_in_fragment_with loose valuation (Expanded_type.to_type e0).
Proof.
  intros Ha. unfold expand_head. rewrite Ha.
  destruct (Typing_env.get_canonical_simple_exn tenv
              (Some Name_mode.in_types) None s)
    as [[c | ] | ]; cbn; [ | | discriminate ].
  - unfold expand_head_of_alias_type. destruct c as [x | sym | c].
    + destruct (Typing_env.find tenv (Name_var x) (Some (kind t)))
        as [ty | ] eqn:Hf; cbn; [ | discriminate ].
      intros He. exact (of_non_alias_fragment valuation ty e0 He
                          (find_fragment valuation tenv Hfrag _ _ ty Hf)).
    + destruct (Typing_env.find tenv (Name_symbol sym) (Some (kind t)))
        as [ty | ] eqn:Hf; cbn; [ | discriminate ].
      intros He. exact (of_non_alias_fragment valuation ty e0 He
                          (find_fragment valuation tenv Hfrag _ _ ty Hf)).
    + intros [= <-]. apply create_const_fragment.
  - intros He. apply (of_non_alias_fragment valuation _ e0 He).
    apply unknown_fragment.
Qed.

Lemma ty_ok_of (w : value) (ty : flambda_type) :
  type_in_fragment_with loose valuation ty ->
  (type_satisfied statics valuation w ty ∨ ∃ k, ty = unknown k) ->
  ty_ok w ty.
Proof.
  intros Hfr Hsat. split; [ | exact Hsat ].
  intros e0 He. exact (expand_head_fragment valuation tenv Hfrag ty e0 He Hfr).
Qed.

(* One field down. *)
Lemma ty_step (f : field) (w w1 : value) (ty : flambda_type) :
  ty_ok w ty -> field_of_value f w = Some w1 ->
  (∀ bn : boxable_number,
     f = Field_boxed_number bn -> kind_of_value w1 = unboxed_kind bn) ->
  type_in_fragment_with loose valuation
    (destructure_field f (expand_head tenv ty))
  ∧ (type_satisfied statics valuation w1
       (destructure_field f (expand_head tenv ty))
     ∨ destructure_field f (expand_head tenv ty) = unknown (U.field_kind f)).
Proof.
  intros [Hexp Hsat] Hfv Hbk.
  assert (Hua : unknown_accessor f = unknown (U.field_kind f)).
  { clear -Hfv. destruct f; cbn [field_of_value] in Hfv; try discriminate Hfv;
      reflexivity. }
  assert (Hunk : type_in_fragment_with loose valuation (unknown_accessor f)
                 ∧ (type_satisfied statics valuation w1 (unknown_accessor f)
                    ∨ unknown_accessor f = unknown (U.field_kind f)))
    by (rewrite Hua; split; [ apply unknown_fragment | right; reflexivity ]).
  destruct Hsat as [Hsat | (k & ->)].
  - destruct (expand_head tenv ty) as [e0 | ] eqn:He; [ | exact Hunk ].
    exact (destructure_field_sound statics valuation f e0 w w1
             (expand_head_sound statics valuation tenv ty e0 w Henv Hsat He)
             (Hexp e0 eq_refl) Hfv Hbk).
  - rewrite expand_unknown. exact Hunk.
Qed.

(* The leaves with no variable. *)
Lemma forgotten_sound (ty : flambda_type) (P : list (list field * flambda_kind))
    (ws : list value) (w_mid : value) :
  Forall2
    (fun (pk : list field * flambda_kind) (w' : value) =>
       value_at_path (fst pk) w_mid = Some w' ∧ kind_of_value w' = snd pk)
    P ws ->
  Forall2
    (fun (l : unboxed_leaf) (w' : value) =>
       type_satisfied statics' valuation' w' (leaf_rewritten ty l))
    (map (fun pk => (fst pk, snd pk, None)) P) ws.
Proof.
  induction 1 as [ | [p k] w' P ws [_ Hk] _ IH]; constructor; [ | exact IH ].
  cbn [leaf_rewritten fst snd] in *.
  exact (rw_forgets_unknown _ At_least_one_source_no_usages k w' eq_refl Hk).
Qed.

Lemma forgotten_leaves_eq (f : field) (u : U.unboxed_field) :
  forgotten_leaves f u
  = map (fun pk => (fst pk, snd pk, None))
      (map (fun pk => (f :: fst pk, snd pk))
         (unboxed_field_paths (U.field_kind f) u)).
Proof. unfold forgotten_leaves. rewrite map_map. reflexivity. Qed.


(* The names that the uses read from are uses of are unboxed. *)
Lemma unboxed_has (y : node) :
  U.has_to_be_unboxed dominated to_unbox y = true ->
  ∃ fs : U.unboxed_fields, (y, fs) ∈ unboxed.
Proof.
  intros Hy. unfold U.unit_unboxed_fields.
  exact (unboxed_fields_of_names_has F T cm dominated to_unbox _ y Hy).
Qed.

Lemma paths_step (f : field) (w_mid field' : value)
    (P : list (list field * flambda_kind)) (ws : list value) :
  field_of_value f w_mid = Some field' ->
  Forall2
    (fun (pk : list field * flambda_kind) (w' : value) =>
       value_at_path (fst pk) w_mid = Some w' ∧ kind_of_value w' = snd pk)
    (map (fun pk => (f :: fst pk, snd pk)) P) ws ->
  Forall2
    (fun (pk : list field * flambda_kind) (w' : value) =>
       value_at_path (fst pk) field' = Some w' ∧ kind_of_value w' = snd pk)
    P ws.
Proof.
  intros Hfv. revert ws. induction P as [ | pk P IH]; intros ws H;
    inversion H; subst; constructor; [ | exact (IH _ H4) ].
  destruct H2 as [Hv Hk]. cbn [value_at_path fst] in Hv. rewrite Hfv in Hv.
  split; [ exact Hv | exact Hk ].
Qed.

Lemma Forall2_prefix (f : field) (ty : flambda_type) (L : list unboxed_leaf)
    (ws : list value) :
  Forall2
    (fun (l : unboxed_leaf) (w' : value) =>
       type_satisfied statics' valuation' w'
         (leaf_rewritten (destructure_field f (expand_head tenv ty)) l))
    L ws ->
  Forall2
    (fun (l : unboxed_leaf) (w' : value) =>
       type_satisfied statics' valuation' w' (leaf_rewritten ty l))
    (map (fun l => let '(p, k, m) := l in (f :: p, k, m)) L) ws.
Proof.
  induction 1 as [ | [[p k] m] w' L ws H _ IH]; constructor; [ | exact IH ].
  destruct m; exact H.
Qed.

(* The level of a field unboxed in turn. *)
Lemma nested_level (n b : node) (uses : list node) (i : nat)
    (flow_to : list node) (s from : node) :
  level_ok n b uses -> may_come_from sol b n ->
  g_constructor G b (Field_block i Value) from ->
  s_has_usage sol from = true ->
  get_single_field_source ctx b (Field_block i Value)
  = Field_one_source s ->
  (Field_block i Value, U.Use_known flow_to) ∈ U.get_fields F T uses ->
  forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true ->
  level_ok from s (get_direct_usages ctx flow_to).
Proof.
  intros Hl Hmb Hcons Hhf Hsrc Hin Hall.
  pose proof (get_single_field_source_spec ctx b (Field_block i Value)) as Hs.
  rewrite Hsrc in Hs. cbn [plain_context rc_tables rc_facts] in Hs.
  destruct (Hs from Hcons) as [Hnas Hone].
  pose proof (get_fields_use F T uses _ _ Hin) as (_ & Hfs & Hnot_any & Hys).
  split; [ | split; [ exact Hhf | split; [ | split ] ] ].
  - intros a Ha Hha. destruct Ha as (_ & [Has | Hsrc'] & _);
      [ congruence | exact (Hone a Hsrc' Hha) ].
  - destruct (s_any_usage sol from) eqn:Haf; [ left; reflexivity | right ].
    assert (Hnb : s_any_usage sol b = false).
    { apply not_true_iff_false. intros H.
      rewrite (any_usage_constructor _ _ _ Hcl b _ from H Hcons
                 (unboxed_not_local_block i Value)) in Haf.
      discriminate Haf. }
    intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & _).
    cbn [plain_context rc_tables rc_facts] in Hyz.
    destruct (Hys y Hy) as (_ & u & Hacc & Hu).
    pose proof Hu as Hu'. apply mem_node_In in Hu'.
    destruct (level_uses n b uses u Hl Hmb Hu') as [Hbu | Hab];
      [ | congruence ].
    pose proof (alias_constructor_usage _ _ _ Hcl b u _ y from Hcons Hbu
                  Hnb
                  Hacc) as Halias.
    exact (usages_alias _ _ _ Hcl y from z Hyz
             (Hnot_any y u Hacc Hu Hfs)
             Halias Haf).
  - intros z Hz. apply get_direct_usages_iff in Hz as (_ & _ & _ & Hhz).
    exact Hhz.
  - intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & _).
    rewrite forallb_forall in Hall.
    destruct (unboxed_has y (Hall y Hy)) as (fs & Hfs').
    exists y, fs. split; [ exact Hfs' | exact Hyz ].
Qed.

(* The fields read from the uses of a name, as the analysis reads them. *)
Lemma nested_shape (flow_to : list node) (fuel : nat) (s : node)
    (next : positive) :
  forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true ->
  mk_shape (get_direct_usages ctx flow_to)
    (fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel s
            (U.get_fields F T
               (U.add_usages_through_function_slots F T cm true
                  (U.get_direct_usages T flow_to)))
            next)).
Proof.
  intros Hall. exists fuel, s, next.
  rewrite (add_usages_of_unboxed F T cm unboxed true _ Huses).
  - rewrite (get_fields_ext F T (U.get_direct_usages T flow_to)
               (get_direct_usages ctx flow_to)); [ reflexivity | ].
    apply mem_node_iff_eq. intros z.
    rewrite (direct_usages_agree ctx flow_to z). reflexivity.
  - intros z Hz. apply (direct_usages_agree ctx) in Hz.
    apply get_direct_usages_iff in Hz as (y & Hy & Hyz & _).
    rewrite forallb_forall in Hall.
    destruct (unboxed_has y (Hall y Hy)) as (fs & Hfs').
    exists y, fs. split; [ exact Hfs' | exact Hyz ].
Qed.

Definition leaf_value_rel (w_mid : value) (pk : list field * flambda_kind)
    (w' : value)
    : Prop :=
  value_at_path (fst pk) w_mid = Some w' ∧ kind_of_value w' = snd pk.

(* The leaves, for a rewriting [rw] of the types of the leaves with a
   variable, sound of a value held in a field other than a function slot,
   and [rwn] of those with none: the rewriting of the result types, and
   that of the closures whose representation changes. *)
Section Leaves_with.

Variable rw : rewrite_metadata -> flambda_type -> flambda_type.
Variable rwn : flambda_kind -> flambda_type.

Hypothesis Hrwn : ∀ (k : flambda_kind) (w' : value),
  kind_of_value w' = k -> type_satisfied statics' valuation' w' (rwn k).

Hypothesis Hrw : ∀ (m : rewrite_metadata) (t : flambda_type) (v v' : value),
  type_in_fragment_with loose valuation t ->
  (∃ c : const, v = Value_const c ∧ v' = v)
  ∨ (∃ (a from : node) (f : field),
       g_constructor G a f from
       ∧ (∀ g : function_slot, f <> Field_function_slot g)
       ∧ rebuilt_value G sol v from v' ∧ metadata_at sol m from
       ∧ (forgets m = false -> s_has_usage sol from = true)) ->
  type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v' (rw m t).

Definition leaf_rewritten_with (ty : flambda_type) (l : unboxed_leaf)
    : flambda_type :=
  let '(path, k, m) := l in
  match m with
  | None => rwn k
  | Some m => rw m (destructure_path tenv path ty)
  end.

Definition leaf_type_rel_with (ty : flambda_type) (l : unboxed_leaf)
    (w' : value) : Prop :=
  type_satisfied statics' valuation' w' (leaf_rewritten_with ty l).

Lemma forgotten_sound_with (ty : flambda_type)
    (P : list (list field * flambda_kind)) (ws : list value) (w_mid : value)
    :
  Forall2 (leaf_value_rel w_mid) P ws ->
  Forall2 (leaf_type_rel_with ty) (map (fun pk => (fst pk, snd pk, None)) P)
    ws.
Proof.
  induction 1 as [ | [p k] w' P ws [_ Hk] _ IH]; constructor; [ | exact IH ].
  exact (Hrwn k w' Hk).
Qed.

Lemma Forall2_prefix_with (f : field) (ty : flambda_type)
    (L : list unboxed_leaf) (ws : list value) :
  Forall2 (leaf_type_rel_with (destructure_field f (expand_head tenv ty))) L
    ws ->
  Forall2 (leaf_type_rel_with ty)
    (map (fun l => let '(p, k, m) := l in (f :: p, k, m)) L) ws.
Proof.
  induction 1 as [ | [[p k] m] w' L ws H _ IH]; constructor; [ | exact IH ].
  destruct m; exact H.
Qed.

(* A leaf that is a field of the allocation of a level. *)
Lemma leaf_sound_with (n b : node) (uses : list node) (f : field)
    (use : U.field_use) (w w_mid w' : value) (ty : flambda_type) :
  level_ok n b uses -> rebuilt_value G sol w n w_mid -> ty_ok w ty ->
  (f, use) ∈ U.get_fields F T uses ->
  value_at_path [f] w_mid = Some w' -> kind_of_value w' = U.field_kind f ->
  type_satisfied statics' valuation' w'
    (rw (pattern_metadata ctx (get_single_field_source ctx b f) use)
       (destructure_field f (expand_head tenv ty))).
Proof.
  intros Hl Hrv Hty Hin Hv Hk. cbn [value_at_path] in Hv.
  destruct (field_of_value f w_mid) as [w1 | ] eqn:Hfv; [ | discriminate Hv ].
  injection Hv as ->.
  destruct f as [i k | | | | | | bn | | ]; cbn [field_of_value] in Hfv;
    try discriminate Hfv.
  - destruct w_mid as [ | | | | tag fields' | | | | ]; try discriminate Hfv.
    destruct (rebuilt_block_inv G sol w n tag fields' Hrv)
      as (fields & a & -> & Hma & Hha & Hfields).
    pose proof (proj1 Hl a Hma Hha) as ->.
    destruct (fields_rebuilt_nth _ fields fields' 0 i w' Hfields Hfv)
      as (field & Hn & Hfr).
    cbn [Nat.add] in Hfr.
    pose proof (field_rebuilt_kind G sol b i field w' Hfr) as Hkf.
    destruct Hfr as (from & Hcons & Hused & _).
    cbn [U.field_kind] in Hk. rewrite Hkf in Hk. subst k.
    pose proof (level_field_used n b uses _ use from Hl Hma Hcons
                  (unboxed_not_local_block _ _) Hin) as Hfu.
    destruct (Hused Hfu) as [Hhu Hrv'].
    destruct (ty_step (Field_block i (kind_of_value field))
                (Value_block tag fields) field ty Hty Hn
                (fun bn H => ltac:(discriminate H))) as [Hfr1 Hsat1].
    assert (Hsat : type_satisfied statics valuation field
                     (destructure_field (Field_block i (kind_of_value field))
                        (expand_head tenv ty))).
    { destruct Hsat1 as [Hsat1 | ->]; [ exact Hsat1 | ].
      apply unknown_satisfied. reflexivity. }
    apply (Hrw _ _ field w' Hfr1); [ | exact Hsat ].
    right. exists b, from, (Field_block i (kind_of_value field)).
    split; [ exact Hcons | split; [ intros g Hg; discriminate Hg | ] ].
    split; [ exact Hrv' | split; [ | intros _; exact Hhu ] ].
    exact (level_metadata_at n b uses _ use from Hl Hma Hcons
             (unboxed_not_local_block _ _) Hin).
  - destruct w_mid as [ | | | | | | c | | ]; try discriminate Hfv.
    injection Hfv as <-.
    pose proof (rebuilt_boxed_inv G sol w n c Hrv) as ->.
    destruct (ty_step (Field_boxed_number bn) (Value_boxed_number c)
                (Value_const c) ty Hty eq_refl
                (fun bn' H => ltac:(injection H as <-; exact Hk)))
      as [Hfr1 Hsat1].
    assert (Hsat : type_satisfied statics valuation (Value_const c)
                     (destructure_field (Field_boxed_number bn)
                        (expand_head tenv ty))).
    { destruct Hsat1 as [Hsat1 | Heq]; [ exact Hsat1 | rewrite Heq ].
      apply unknown_satisfied. exact Hk. }
    apply (Hrw _ _ (Value_const c) (Value_const c) Hfr1); [ | exact Hsat ].
    left. exists c. split; reflexivity.
Qed.

(* The leaves of every level. *)
Lemma leaves_sound_with :
  ∀ u : U.unboxed_field,
    match u with
    | U.Not_unboxed _ => True
    | U.Unboxed fields =>
      ∀ (kind : flambda_kind) (uses : list node) (b n : node)
        (w w_mid : value) (ty : flambda_type) (ws : list value),
        level_ok n b uses -> mk_shape uses fields ->
        rebuilt_value G sol w n w_mid -> ty_ok w ty ->
        Forall2 (leaf_value_rel w_mid)
          (unboxed_field_paths kind (U.Unboxed fields)) ws ->
        Forall2 (leaf_type_rel_with ty)
          (unboxed_leaves ctx cm kind uses b (U.Unboxed fields))
          ws
    end.
Proof.
  refine (URP.unboxed_field_rec _ _ _); [ intros; exact I | ].
  intros fields IH kind uses b n w w_mid ty ws Hl Hmk Hrv Hty Hp.
  destruct Hmk as (fuel & blk & next & Hfields).
  assert (Hnested :
    ∀ (f : field) (nested : U.unboxed_fields),
      (f, U.Unboxed nested) ∈ fields ->
      ∃ (flow_to : list node) (fuel' : nat) (source : node)
        (next' : positive),
        (f, U.Use_known flow_to) ∈ U.get_fields F T uses
        ∧ forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true
        ∧ nested
          = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel' source
                   (U.get_fields F T
                      (U.add_usages_through_function_slots F T cm true
                         (U.get_direct_usages T flow_to)))
                   next')).
  { intros f nested Hin. rewrite Hfields in Hin.
    exact (mk_unboxed_fields_nested F T cm dominated to_unbox fuel blk _ next
             f nested Hin). }
  clear Hfields fuel blk next.
  cbn [unboxed_leaves unboxed_field_paths] in Hp |- *.
  rewrite (level_reads n b uses Hl).
  set (fg := forgets_class _). clearbody fg.
  revert IH Hnested ws Hp.
  induction fields as [ | [f u] fields IHl]; intros IH Hnested ws Hp.
  { inversion Hp. constructor. }
  cbn beta iota in Hp |- *.
  apply Forall2_app_inv_l in Hp as (ws1 & ws2 & Hp1 & Hp2 & ->).
  apply Forall2_app.
  2: { apply IHl; [ intros f' u' H; exact (IH f' u' (or_intror H))
                  | intros f' n' H; exact (Hnested f' n' (or_intror H))
                  | exact Hp2 ]. }
  clear IHl Hp2.
  assert (Hforgot : Forall2 (leaf_type_rel_with ty) (forgotten_leaves f u)
                      ws1).
  { rewrite forgotten_leaves_eq.
    exact (forgotten_sound_with ty _ ws1 w_mid Hp1). }
  destruct (Keyed.lookup field_eqb f
              (U.get_fields (rc_facts ctx) (rc_tables ctx) uses))
    as [use | ] eqn:Hlk; [ | exact Hforgot ].
  apply (keyed_lookup_in field_eqb URP.field_eqb_decides) in Hlk.
  change (U.get_fields (rc_facts ctx) (rc_tables ctx) uses)
    with (U.get_fields F T uses) in Hlk.
  destruct fg; [ exact Hforgot | ].
  destruct u as [v | nested].
  - (* a leaf *)
    cbn [unboxed_field_paths map fst snd] in Hp1.
    inversion Hp1 as [ | pk w' P ws' [Hv Hk] Hnil]; subst.
    inversion Hnil; subst.
    constructor; [ | constructor ].
    exact (leaf_sound_with n b uses f use w w_mid w' ty Hl Hrv Hty Hlk Hv Hk).
  - (* a field unboxed in turn *)
    destruct use as [ | flow_to]; [ exact Hforgot | ].
    destruct (get_single_field_source ctx b f) as [ | s | ] eqn:Hsrc;
      try exact Hforgot.
    destruct ws1 as [ | w0 ws1].
    { pose proof (unboxed_leaves_paths ctx cm (U.Unboxed nested)
                    (U.field_kind f) (get_direct_usages ctx flow_to) s)
        as Hstrip.
      inversion Hp1 as [Hnil | ]. symmetry in Hnil.
      apply map_eq_nil in Hnil.
      change (unboxed_field_paths (U.field_kind f) (U.Unboxed nested) = [])
        in Hnil.
      rewrite Hnil in Hstrip. apply map_eq_nil in Hstrip.
      rewrite Hstrip. constructor. }
    destruct (unboxed_field_paths (U.field_kind f) (U.Unboxed nested))
      as [ | [p0 k0] P] eqn:Hpaths; [ inversion Hp1 | ].
    pose proof (unboxed_field_paths_cons (U.field_kind f) nested p0 k0)
      as Hp0. rewrite Hpaths in Hp0. specialize (Hp0 (or_introl eq_refl)).
    inversion Hp1 as [ | pk w' P' ws' [Hv0 _] _]; subst.
    cbn [value_at_path fst] in Hv0.
    destruct (field_of_value f w_mid) as [field' | ] eqn:Hfv;
      [ | discriminate Hv0 ].
    destruct p0 as [ | f2 p0]; [ contradiction | ].
    cbn [value_at_path] in Hv0.
    destruct (field_of_value f2 field') as [x2 | ] eqn:Hf2;
      [ clear Hv0 | discriminate Hv0 ].
    destruct f as [i k | | | | | | bn | | ]; cbn [field_of_value] in Hfv;
      try discriminate Hfv.
    2: { destruct w_mid; try discriminate Hfv. injection Hfv as <-.
         destruct f2; discriminate Hf2. }
    destruct w_mid as [ | | | | tag fields' | | | | ]; try discriminate Hfv.
    destruct (rebuilt_block_inv G sol w n tag fields' Hrv)
      as (fields0 & a & -> & Hma & Hha & Hfields0).
    pose proof (proj1 Hl a Hma Hha) as ->.
    destruct (fields_rebuilt_nth _ fields0 fields' 0 i field' Hfields0 Hfv)
      as (field & Hn & Hfr).
    cbn [Nat.add] in Hfr.
    destruct Hfr as (from & Hcons & Hused & Hunused).
    assert (Hfu : s_field_used sol b (Field_block i (kind_of_value field))
                  = true).
    { destruct (s_field_used sol b (Field_block i (kind_of_value field)))
        eqn:Hfu; [ reflexivity | ].
      rewrite (Hunused eq_refl) in Hf2. destruct f2; discriminate Hf2. }
    destruct (Hused Hfu) as [Hhf Hrv'].
    assert (Hkv : kind_of_value field = Value).
    { rewrite <- (rebuilt_value_kind G sol field from field' Hrv').
      destruct field'; try (destruct f2; discriminate Hf2); reflexivity. }
    rewrite Hkv in Hcons.
    destruct (get_single_field_source_one_constructor ctx b _ s Hsrc)
      as (from_k & Hcons_k).
    pose proof (Hkinds b from_k from i k Value Hcons_k Hcons) as ->.
    destruct (Hnested _ nested (or_introl eq_refl))
      as (flow_to' & fuel' & s' & next' & Hin' & Hall & Hnested_eq).
    pose proof (get_fields_functional F T uses _ _ _ Hlk Hin') as Heq.
    injection Heq as <-.
    pose proof (IH _ (U.Unboxed nested) (or_introl eq_refl)) as IHn.
    cbn beta iota in IHn.
    rewrite <- Hpaths in Hp1.
    apply Forall2_prefix_with.
    apply (IHn (U.field_kind (Field_block i Value))
             (get_direct_usages ctx flow_to) s from field field').
    + exact (nested_level n b uses i flow_to s from Hl Hma Hcons Hhf Hsrc
               Hlk Hall).
    + rewrite Hnested_eq. exact (nested_shape flow_to fuel' s' next' Hall).
    + exact Hrv'.
    + destruct (ty_step (Field_block i Value) (Value_block tag fields0) field
                  ty Hty Hn (fun bn H => ltac:(discriminate H)))
        as [Hfr1 Hsat1].
      apply (ty_ok_of field _ Hfr1).
      destruct Hsat1 as [Hsat1 | Heq]; [ left; exact Hsat1 | right ].
      exists Value. exact Heq.
    + exact (paths_step (Field_block i Value) (Value_block tag fields')
               field' _ _ Hfv Hp1).
Qed.

End Leaves_with.

(* The rewriting of the result types, as [Leaves_with] asks. *)
Definition rw_result (m : rewrite_metadata) (t : flambda_type) : flambda_type :=
  rewrite_arbitrary fx ctx tenv canon (rewrite_fuel tenv t) m t.

Definition rwn_result (k : flambda_kind) : flambda_type :=
  rewrite_arbitrary fx ctx tenv canon (rewrite_fuel tenv (unknown k))
    At_least_one_source_no_usages (unknown k).

Lemma rwn_result_sound (k : flambda_kind) (w' : value) :
  kind_of_value w' = k -> type_satisfied statics' valuation' w' (rwn_result k).
Proof.
  intros Hk.
  exact (rw_forgets_unknown _ At_least_one_source_no_usages k w' eq_refl Hk).
Qed.

Lemma rw_result_sound (m : rewrite_metadata) (t : flambda_type)
    (v v' : value) :
  type_in_fragment_with loose valuation t ->
  (∃ c : const, v = Value_const c ∧ v' = v)
  ∨ (∃ (a from : node) (f : field),
       g_constructor G a f from
       ∧ (∀ g : function_slot, f <> Field_function_slot g)
       ∧ rebuilt_value G sol v from v' ∧ metadata_at sol m from
       ∧ (forgets m = false -> s_has_usage sol from = true)) ->
  type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v' (rw_result m t).
Proof.
  intros Ht Hv Hsat. apply (rw_sound_arbitrary _ m t v v' Ht); [ | exact Hsat ].
  destruct Hv as [Hc | (a & from & f & _ & _ & H)]; [ left; exact Hc | ].
  right. exists from. exact H.
Qed.

Lemma leaf_rewritten_result (ty : flambda_type) (l : unboxed_leaf) :
  leaf_rewritten ty l = leaf_rewritten_with rw_result rwn_result ty l.
Proof. destruct l as [[p k] [m | ]]; reflexivity. Qed.

(* A leaf that is a field of the allocation of a level. *)
Lemma leaf_sound (n b : node) (uses : list node) (f : field)
    (use : U.field_use) (w w_mid w' : value) (ty : flambda_type) :
  level_ok n b uses -> rebuilt_value G sol w n w_mid -> ty_ok w ty ->
  (f, use) ∈ U.get_fields F T uses ->
  value_at_path [f] w_mid = Some w' -> kind_of_value w' = U.field_kind f ->
  type_satisfied statics' valuation' w'
    (rewrite_arbitrary fx ctx tenv canon
       (rewrite_fuel tenv (destructure_field f (expand_head tenv ty)))
       (pattern_metadata ctx (get_single_field_source ctx b f) use)
       (destructure_field f (expand_head tenv ty))).
Proof.
  exact (leaf_sound_with rw_result rw_result_sound n b uses f use w w_mid w'
           ty).
Qed.

Definition leaf_type_rel (ty : flambda_type) (l : unboxed_leaf) (w' : value)
    : Prop :=
  type_satisfied statics' valuation' w' (leaf_rewritten ty l).

(* The leaves of every level. *)
Lemma leaves_sound :
  ∀ u : U.unboxed_field,
    match u with
    | U.Not_unboxed _ => True
    | U.Unboxed fields =>
      ∀ (kind : flambda_kind) (uses : list node) (b n : node)
        (w w_mid : value) (ty : flambda_type) (ws : list value),
        level_ok n b uses -> mk_shape uses fields ->
        rebuilt_value G sol w n w_mid -> ty_ok w ty ->
        Forall2 (leaf_value_rel w_mid)
          (unboxed_field_paths kind (U.Unboxed fields)) ws ->
        Forall2 (leaf_type_rel ty)
          (unboxed_leaves ctx cm kind uses b (U.Unboxed fields))
          ws
    end.
Proof.
  intros u.
  pose proof (leaves_sound_with rw_result rwn_result rwn_result_sound
                rw_result_sound u) as H.
  destruct u as [v | fields]; [ exact I | ].
  intros kind uses b n w w_mid ty ws Hl Hmk Hrv Hty Hp.
  eapply Forall2_impl;
    [ | exact (H kind uses b n w w_mid ty ws Hl Hmk Hrv Hty Hp) ].
  intros l w' Hw. unfold leaf_type_rel. rewrite leaf_rewritten_result.
  exact Hw.
Qed.

(* A value with a field below it is of kind value. *)
Lemma path_kind_value (v v_mid w0 : value) (n : node) (f : field)
    (p : list field) :
  rebuilt_value G sol v n v_mid -> value_at_path (f :: p) v_mid = Some w0 ->
  kind_of_value v = Value.
Proof.
  intros Hrv Hp. cbn [value_at_path] in Hp.
  destruct (field_of_value f v_mid) as [x | ] eqn:Hfv; [ | discriminate Hp ].
  destruct f; cbn [field_of_value] in Hfv; try discriminate Hfv;
    destruct v_mid; try discriminate Hfv.
  - destruct (rebuilt_block_inv G sol v n _ _ Hrv) as (fs & a & -> & _).
    reflexivity.
  - rewrite (rebuilt_boxed_inv G sol v n _ Hrv). reflexivity.
Qed.

Lemma Forall2_sat_map (g : unboxed_leaf -> flambda_type)
    (leaves : list unboxed_leaf) (ws : list value) :
  Forall2 (fun l w' => type_satisfied statics' valuation' w' (g l)) leaves ws ->
  Forall2 (type_satisfied statics' valuation') ws (map g leaves).
Proof. induction 1; constructor; assumption. Qed.

(* The leaves of the unboxed fields [fields] of the node [x], as
   [unboxed_var_leaves] has them of the node of a variable. *)
Definition node_leaves (x : node) (fields : U.unboxed_fields)
    : list unboxed_leaf :=
  match get_usages ctx x, get_single_source ctx x with
  | Ok usages, Ok allocation_point =>
    unboxed_leaves ctx cm Value usages allocation_point (U.Unboxed fields)
  | _, _ =>
    map (fun pk => (fst pk, snd pk, None))
      (unboxed_field_paths Value (U.Unboxed fields))
  end.

(* [rewrite_unboxed_result_type_sound_in] of the unboxed fields of a node
   [x], the types of the leaves written as [rewrite_unboxed_result_type]
   writes them of the node of a variable. *)
Lemma rewrite_unboxed_result_type_sound_at (x : node) (type_var : variable)
    (fields : U.unboxed_fields) (v v_mid : value) (ws : list value) :
  Keyed.lookup node_eqb x unboxed = Some fields ->
  lookup type_var valuation = Some v ->
  rebuilt_value G sol v x v_mid ->
  unboxed_values fields v_mid ws ->
  Forall2 (type_satisfied statics' valuation') ws
    (map
       (fun p =>
          rewrite_arbitrary fx ctx tenv canon (rewrite_fuel tenv (snd p))
            (fst p) (snd p))
       (map
          (fun l =>
             let '(path, k, m) := l in
             match m with
             | None => (At_least_one_source_no_usages, unknown k)
             | Some m =>
               (m, destructure_path tenv path (result_alias tenv type_var))
             end)
          (node_leaves x fields))).
Proof.
  intros Hlk Hv Hrv Hws.
  rewrite map_map.
  rewrite map_ext with (g := leaf_rewritten (result_alias tenv type_var));
    [ | intros [[p k] [m | ]]; reflexivity ].
  apply Forall2_sat_map.
  unfold unboxed_values in Hws.
  change (UCS.fields_paths fields)
    with (unboxed_field_paths Value (U.Unboxed fields)) in Hws.
  apply (keyed_lookup_in node_eqb node_eqb_decides) in Hlk.
  unfold node_leaves.
  pose proof (get_usages_spec ctx x) as Hgus.
  pose proof (get_single_source_spec ctx x) as Hgss.
  cbn [plain_context rc_tables rc_facts] in Hgus, Hgss.
  destruct (get_usages ctx x) as [ | usages | ];
    [ exact (forgotten_sound _ _ ws v_mid Hws) | |
      exact (forgotten_sound _ _ ws v_mid Hws) ].
  destruct (get_single_source ctx x) as [ | ap | ];
    [ exact (forgotten_sound _ _ ws v_mid Hws) | |
      exact (forgotten_sound _ _ ws v_mid Hws) ].
  destruct Hgus as (Hhu & Hnau & Hus). destruct Hgss as (Hhs & Hnas & Hone).
  destruct ws as [ | w0 ws].
  { inversion Hws as [Hnil | ]. symmetry in Hnil.
    change (unboxed_field_paths Value (U.Unboxed fields) = []) in Hnil.
    pose proof (unboxed_leaves_paths ctx cm (U.Unboxed fields) Value usages ap)
      as Hstrip.
    rewrite Hnil in Hstrip. apply map_eq_nil in Hstrip.
    rewrite Hstrip. constructor. }
  assert (Hkv : kind_of_value v = Value).
  { destruct (unboxed_field_paths Value (U.Unboxed fields))
      as [ | [p0 k0] P] eqn:Hpaths; [ inversion Hws | ].
    pose proof (unboxed_field_paths_cons Value fields p0 k0) as Hp0.
    rewrite Hpaths in Hp0. specialize (Hp0 (or_introl eq_refl)).
    inversion Hws as [ | pk w' P' ws' [Hv0 _] _]; subst.
    destruct p0 as [ | f0 p0]; [ contradiction | ].
    exact (path_kind_value v v_mid w0 _ f0 p0 Hrv Hv0). }
  apply (leaves_sound (U.Unboxed fields) Value usages ap x v v_mid).
  - split; [ | split; [ exact Hhu | split; [ | split ] ] ].
    + intros a (_ & [Has | Hsrc] & _) Hha; [ congruence | ].
      exact (Hone a Hsrc Hha).
    + right. intros u Hu. exact (proj1 (proj1 (Hus u) Hu)).
    + intros u Hu. exact (proj2 (proj1 (Hus u) Hu)).
    + intros u Hu. exists x, fields.
      split; [ exact Hlk | exact (proj1 (proj1 (Hus u) Hu)) ].
  - destruct (URP.unboxed_fields_of_names_in F T cm dominated to_unbox _ x
                fields Hlk)
      as (a & next' & Hf).
    exists (UF.unboxing_depth T), a, next'. rewrite Hf.
    rewrite (add_usages_of_unboxed F T cm unboxed true _ Huses).
    + rewrite (get_fields_ext F T (U.get_direct_usages T [x]) usages);
        [ reflexivity | ].
      apply mem_node_iff_eq. intros z.
      rewrite <- (direct_usages_agree ctx [x] z).
      rewrite get_direct_usages_iff, (Hus z). split.
      * intros (y & [<- | []] & Hyz & Hhz). split; assumption.
      * intros [Hxz Hhz]. exists x.
        split; [ left; reflexivity | split; assumption ].
    + intros z Hz. exists x, fields.
      split; [ exact Hlk | ].
      exact (proj1 (URP.get_direct_usages_in T _ z Hz)).
  - exact Hrv.
  - unfold result_alias. split.
    + intros e0 He.
      apply (expand_alias_fragment
               (alias_type_of (kind_of_name tenv (Name_var type_var))
                  (Var type_var))
               (Var type_var) e0); [ | exact He ].
      destruct (kind_of_name tenv (Name_var type_var)) as [ | [] | | ];
        reflexivity.
    + left. apply alias_satisfied. split; [ exact Hv | ].
      unfold kind_of_name.
      destruct (Typing_env.find tenv (Name_var type_var) None)
        as [ty0 | ] eqn:Hf; [ | exact Hkv ].
      exact (type_satisfied_kind _ _ _ _
               (find_satisfied_strictly statics valuation tenv
                  (Name_var type_var) None ty0 v Henv Hf Hv)).
  - exact Hws.
Qed.

Lemma rewrite_unboxed_result_type_sound_in (code_var type_var : variable)
    (fields : U.unboxed_fields) (v v_mid : value) (ws : list value) :
  Keyed.lookup node_eqb (Node_variable code_var) unboxed = Some fields ->
  lookup type_var valuation = Some v ->
  rebuilt_value G sol v (Node_variable code_var) v_mid ->
  unboxed_values fields v_mid ws ->
  Forall2 (type_satisfied statics' valuation') ws
    (rewrite_unboxed_result_type fx ctx tenv cm canon code_var type_var
       fields).
Proof. exact (rewrite_unboxed_result_type_sound_at (Node_variable code_var)
                type_var fields v v_mid ws). Qed.

End Unboxed_sound.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_unboxed_result_type_sound :
  schedule_unboxed_result_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unboxed_result_type_sound_landed :
  schedule_unboxed_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_unboxed_result_type_sound :
  schedule_unaliased_unboxed_result_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_unboxed_result_type_sound_landed :
  schedule_unaliased_unboxed_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unboxed_result_type_sound_local :
  schedule_unboxed_result_type_sound_local_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unboxed_result_type_sound_local_landed :
  schedule_unboxed_result_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_unboxed_result_local :
  schedule_unaliased_unboxed_result_local_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_unboxed_result_local_landed :
  schedule_unaliased_unboxed_result_local_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.
